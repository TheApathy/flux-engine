// SPDX-License-Identifier: AGPL-3.0-only

//! Multi-GPU TP/EP/PP cluster topology and Disaggregated Prefill-Decode (PD)
//! KV-cache handoff planner.
//!
//! This module provides pure, fail-closed, `Send + Sync` data contracts for:
//! - Validating tensor-parallel (`TP`), expert-parallel (`EP`), and
//!   pipeline-parallel (`PP`) sharding dimensions against model geometry.
//! - Computing per-rank KV-head, MoE expert, and transformer layer ranges plus
//!   conservative interconnect KV-transfer bandwidth floors.
//! - Building deterministic, 256-byte zero-copy-aligned KV-block handoff
//!   tickets between [`NodeRole::Prefill`] and [`NodeRole::Decode`] pools with
//!   a platform-independent 64-bit FNV-1a integrity checksum.

use std::error::Error;
use std::fmt;

use serde::{Deserialize, Serialize};

/// Required byte alignment for zero-copy GPU P2P / GPUDirect RDMA KV-block transfers.
pub const KV_HANDOFF_ALIGNMENT_BYTES: usize = 256;

/// Conservative KV-transfer bandwidth floor for single-node UMA (e.g., GB10 LPDDR5X): 200 GB/s.
pub const UMA_BANDWIDTH_FLOOR_BYTES_PER_SEC: u64 = 200_000_000_000;

/// Conservative KV-transfer bandwidth floor for NVLink P2P: 400 GB/s.
pub const NVLINK_P2P_BANDWIDTH_FLOOR_BYTES_PER_SEC: u64 = 400_000_000_000;

/// Conservative KV-transfer bandwidth floor for 400GbE RoCEv2 / NDR RDMA: 45 GB/s.
pub const ROCE_RDMA_BANDWIDTH_FLOOR_BYTES_PER_SEC: u64 = 45_000_000_000;

/// Conservative KV-transfer bandwidth floor for TCP fallback: 1 GB/s.
pub const TCP_FALLBACK_BANDWIDTH_FLOOR_BYTES_PER_SEC: u64 = 1_000_000_000;

/// FNV-1a 64-bit offset basis for deterministic cross-platform ticket checksums.
const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

/// FNV-1a 64-bit prime.
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Domain separator tag hashed into every [`KvHandoffTicket`] checksum.
const TICKET_CHECKSUM_DOMAIN: &[u8] = b"flux-engine.cluster_pd.kv_handoff_ticket.v1";

/// Serving role assigned to a node or rank pool in a cluster.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NodeRole {
    /// Combined prefill and decode serving on the same pool.
    Unified,
    /// Disaggregated prefill pool producing initial KV blocks.
    Prefill {
        /// Logical pool identifier for routing and telemetry.
        pool_id: u32,
    },
    /// Disaggregated decode pool consuming transferred KV blocks.
    Decode {
        /// Logical pool identifier for routing and telemetry.
        pool_id: u32,
    },
}

/// Physical interconnect backing P2P or RDMA KV-cache transfers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InterconnectKind {
    /// Single-node unified memory architecture (e.g., NVIDIA GB10 Grace Blackwell).
    UmaSingleNode,
    /// Multi-GPU NVLink peer-to-peer fabric.
    NvLinkP2p,
    /// RoCEv2 / InfiniBand GPUDirect RDMA fabric.
    RoceRdma,
    /// Standard TCP/IP fallback transport.
    TcpFallback,
}

impl InterconnectKind {
    /// Conservative sustained KV-transfer bandwidth floor in bytes per second.
    #[must_use]
    pub const fn kv_bandwidth_floor_bytes_per_sec(self) -> u64 {
        match self {
            Self::UmaSingleNode => UMA_BANDWIDTH_FLOOR_BYTES_PER_SEC,
            Self::NvLinkP2p => NVLINK_P2P_BANDWIDTH_FLOOR_BYTES_PER_SEC,
            Self::RoceRdma => ROCE_RDMA_BANDWIDTH_FLOOR_BYTES_PER_SEC,
            Self::TcpFallback => TCP_FALLBACK_BANDWIDTH_FLOOR_BYTES_PER_SEC,
        }
    }

    /// Conservative sustained KV-transfer bandwidth floor in decimal GB/s.
    #[must_use]
    pub fn kv_bandwidth_floor_gbps(self) -> f64 {
        self.kv_bandwidth_floor_bytes_per_sec() as f64 / 1_000_000_000.0
    }
}

/// Validation failure returned by [`ClusterTopologyPlan::try_new`] and
/// [`KvHandoffPlan::try_build`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClusterPlanError {
    /// A required positive topology or model dimension was zero.
    ZeroDimension {
        /// Field name that was zero.
        name: &'static str,
    },
    /// `num_kv_heads` is not evenly divisible by `tp_size`.
    KvHeadsNotDivisible { num_kv_heads: usize, tp_size: usize },
    /// `num_experts` is non-zero and not evenly divisible by `ep_size`.
    ExpertsNotDivisible { num_experts: usize, ep_size: usize },
    /// `ep_size > 1` was requested for a dense model (`num_experts == 0`).
    ExpertParallelWithoutExperts { ep_size: usize },
    /// `num_layers` is not evenly divisible by `pp_size`.
    LayersNotDivisible { num_layers: usize, pp_size: usize },
    /// Computing `tp_size * ep_size * pp_size` overflowed `usize`.
    WorldSizeOverflow {
        tp_size: usize,
        ep_size: usize,
        pp_size: usize,
    },
    /// A requested global rank is outside `0..world_size`.
    RankOutOfRange { rank: usize, world_size: usize },
    /// A KV handoff was requested with zero KV blocks.
    EmptyKvBlockList,
    /// `kv_bytes_per_block` is zero or not a multiple of [`KV_HANDOFF_ALIGNMENT_BYTES`].
    MisalignedKvBlockSize {
        kv_bytes_per_block: usize,
        required_alignment: usize,
    },
    /// Disaggregated KV handoff requires `NodeRole::Prefill -> NodeRole::Decode`.
    InvalidHandoffRoles {
        source: NodeRole,
        destination: NodeRole,
    },
    /// Computing `kv_block_ids.len() * kv_bytes_per_block` overflowed `u64`.
    TransferBytesOverflow {
        num_blocks: usize,
        kv_bytes_per_block: usize,
    },
}

impl fmt::Display for ClusterPlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension { name } => write!(f, "dimension `{name}` must be >= 1"),
            Self::KvHeadsNotDivisible {
                num_kv_heads,
                tp_size,
            } => write!(
                f,
                "num_kv_heads ({num_kv_heads}) is not divisible by tp_size ({tp_size})"
            ),
            Self::ExpertsNotDivisible {
                num_experts,
                ep_size,
            } => write!(
                f,
                "num_experts ({num_experts}) is not divisible by ep_size ({ep_size})"
            ),
            Self::ExpertParallelWithoutExperts { ep_size } => write!(
                f,
                "ep_size ({ep_size}) must be 1 when num_experts is 0 (dense model)"
            ),
            Self::LayersNotDivisible {
                num_layers,
                pp_size,
            } => write!(
                f,
                "num_layers ({num_layers}) is not divisible by pp_size ({pp_size})"
            ),
            Self::WorldSizeOverflow {
                tp_size,
                ep_size,
                pp_size,
            } => write!(
                f,
                "world size overflow for tp_size={tp_size}, ep_size={ep_size}, pp_size={pp_size}"
            ),
            Self::RankOutOfRange { rank, world_size } => {
                write!(f, "rank {rank} is out of range for world_size {world_size}")
            }
            Self::EmptyKvBlockList => write!(f, "kv_block_ids must contain at least one block"),
            Self::MisalignedKvBlockSize {
                kv_bytes_per_block,
                required_alignment,
            } => write!(
                f,
                "kv_bytes_per_block ({kv_bytes_per_block}) must be a non-zero multiple of {required_alignment}"
            ),
            Self::InvalidHandoffRoles {
                source,
                destination,
            } => write!(
                f,
                "invalid PD handoff roles: expected Prefill -> Decode, got {source:?} -> {destination:?}"
            ),
            Self::TransferBytesOverflow {
                num_blocks,
                kv_bytes_per_block,
            } => write!(
                f,
                "transfer byte count overflow for {num_blocks} blocks of {kv_bytes_per_block} bytes"
            ),
        }
    }
}

impl Error for ClusterPlanError {}

/// Unvalidated cluster parallelism and model sharding specification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ClusterTopologySpec {
    /// Tensor-parallel degree (`>= 1`).
    pub tp_size: usize,
    /// Expert-parallel degree (`>= 1`).
    pub ep_size: usize,
    /// Pipeline-parallel degree (`>= 1`).
    pub pp_size: usize,
    /// Total transformer layers in the model (`>= 1`).
    pub num_layers: usize,
    /// Total routed MoE experts (`0` for dense models).
    pub num_experts: usize,
    /// Total KV attention heads (`>= 1`).
    pub num_kv_heads: usize,
    /// Interconnect backing P2P/RDMA transfers within or out of this pool.
    pub interconnect: InterconnectKind,
    /// Serving role of this pool.
    pub role: NodeRole,
}

/// Deterministic shard assignment for a single global rank within a [`ClusterTopologyPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RankPlacement {
    /// Global rank index in `0..world_size`.
    pub global_rank: usize,
    /// Tensor-parallel coordinate in `0..tp_size`.
    pub tp_rank: usize,
    /// Expert-parallel coordinate in `0..ep_size`.
    pub ep_rank: usize,
    /// Pipeline-parallel coordinate in `0..pp_size`.
    pub pp_rank: usize,
    /// Inclusive start of this rank's KV-head slice.
    pub kv_head_start: usize,
    /// Exclusive end of this rank's KV-head slice.
    pub kv_head_end: usize,
    /// Inclusive start of this rank's MoE expert slice (`0` for dense models).
    pub ep_start: usize,
    /// Exclusive end of this rank's MoE expert slice (`0` for dense models).
    pub ep_end: usize,
    /// Inclusive start of this rank's transformer layer slice.
    pub pp_start: usize,
    /// Exclusive end of this rank's transformer layer slice.
    pub pp_end: usize,
}

/// Maximum supported global rank count in a single [`ClusterTopologyPlan`].
pub const MAX_CLUSTER_WORLD_SIZE: usize = 65_536;

/// Validated multi-GPU TP/EP/PP cluster topology plan.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "RawClusterTopologyPlan")]
pub struct ClusterTopologyPlan {
    spec: ClusterTopologySpec,
    world_size: usize,
    kv_heads_per_tp_rank: usize,
    experts_per_ep_rank: usize,
    layers_per_pp_rank: usize,
    kv_bandwidth_floor_bytes_per_sec: u64,
    placements: Vec<RankPlacement>,
}

#[derive(Deserialize)]
struct RawClusterTopologyPlan {
    spec: ClusterTopologySpec,
    world_size: usize,
    kv_heads_per_tp_rank: usize,
    experts_per_ep_rank: usize,
    layers_per_pp_rank: usize,
    kv_bandwidth_floor_bytes_per_sec: u64,
    placements: Vec<RankPlacement>,
}

impl TryFrom<RawClusterTopologyPlan> for ClusterTopologyPlan {
    type Error = String;

    fn try_from(raw: RawClusterTopologyPlan) -> Result<Self, Self::Error> {
        let canonical = Self::try_new(raw.spec).map_err(|e| e.to_string())?;
        if raw.world_size != canonical.world_size
            || raw.kv_heads_per_tp_rank != canonical.kv_heads_per_tp_rank
            || raw.experts_per_ep_rank != canonical.experts_per_ep_rank
            || raw.layers_per_pp_rank != canonical.layers_per_pp_rank
            || raw.kv_bandwidth_floor_bytes_per_sec != canonical.kv_bandwidth_floor_bytes_per_sec
            || raw.placements != canonical.placements
        {
            return Err(
                "deserialized ClusterTopologyPlan derived fields do not match spec".to_string(),
            );
        }
        Ok(canonical)
    }
}

impl ClusterTopologyPlan {
    /// Validates `spec` and constructs a deterministic cluster sharding plan.
    ///
    /// Ranks are ordered TP-innermost, EP-middle, PP-outermost so tensor-parallel
    /// peers remain co-located on the fastest local interconnect.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterPlanError`] if any required dimension is zero, any
    /// divisibility invariant fails, `ep_size > 1` is requested for a dense
    /// model (`num_experts == 0`), or the world size overflows `usize`.
    pub fn try_new(spec: ClusterTopologySpec) -> Result<Self, ClusterPlanError> {
        if spec.tp_size == 0 {
            return Err(ClusterPlanError::ZeroDimension { name: "tp_size" });
        }
        if spec.ep_size == 0 {
            return Err(ClusterPlanError::ZeroDimension { name: "ep_size" });
        }
        if spec.pp_size == 0 {
            return Err(ClusterPlanError::ZeroDimension { name: "pp_size" });
        }
        if spec.num_layers == 0 {
            return Err(ClusterPlanError::ZeroDimension { name: "num_layers" });
        }
        if spec.num_kv_heads == 0 {
            return Err(ClusterPlanError::ZeroDimension {
                name: "num_kv_heads",
            });
        }

        if !spec.num_kv_heads.is_multiple_of(spec.tp_size) {
            return Err(ClusterPlanError::KvHeadsNotDivisible {
                num_kv_heads: spec.num_kv_heads,
                tp_size: spec.tp_size,
            });
        }

        if spec.num_experts == 0 {
            if spec.ep_size > 1 {
                return Err(ClusterPlanError::ExpertParallelWithoutExperts {
                    ep_size: spec.ep_size,
                });
            }
        } else if !spec.num_experts.is_multiple_of(spec.ep_size) {
            return Err(ClusterPlanError::ExpertsNotDivisible {
                num_experts: spec.num_experts,
                ep_size: spec.ep_size,
            });
        }

        if !spec.num_layers.is_multiple_of(spec.pp_size) {
            return Err(ClusterPlanError::LayersNotDivisible {
                num_layers: spec.num_layers,
                pp_size: spec.pp_size,
            });
        }

        let tp_ep =
            spec.tp_size
                .checked_mul(spec.ep_size)
                .ok_or(ClusterPlanError::WorldSizeOverflow {
                    tp_size: spec.tp_size,
                    ep_size: spec.ep_size,
                    pp_size: spec.pp_size,
                })?;
        let world_size =
            tp_ep
                .checked_mul(spec.pp_size)
                .ok_or(ClusterPlanError::WorldSizeOverflow {
                    tp_size: spec.tp_size,
                    ep_size: spec.ep_size,
                    pp_size: spec.pp_size,
                })?;
        if world_size > MAX_CLUSTER_WORLD_SIZE {
            return Err(ClusterPlanError::WorldSizeOverflow {
                tp_size: spec.tp_size,
                ep_size: spec.ep_size,
                pp_size: spec.pp_size,
            });
        }

        let kv_heads_per_tp_rank = spec.num_kv_heads / spec.tp_size;
        let experts_per_ep_rank = spec.num_experts / spec.ep_size;
        let layers_per_pp_rank = spec.num_layers / spec.pp_size;
        let kv_bandwidth_floor_bytes_per_sec = spec.interconnect.kv_bandwidth_floor_bytes_per_sec();

        let mut placements = Vec::new();
        placements.try_reserve_exact(world_size).map_err(|_| {
            ClusterPlanError::WorldSizeOverflow {
                tp_size: spec.tp_size,
                ep_size: spec.ep_size,
                pp_size: spec.pp_size,
            }
        })?;
        for global_rank in 0..world_size {
            let tp_rank = global_rank % spec.tp_size;
            let ep_rank = (global_rank / spec.tp_size) % spec.ep_size;
            let pp_rank = global_rank / tp_ep;

            let kv_head_start = tp_rank * kv_heads_per_tp_rank;
            let kv_head_end = kv_head_start + kv_heads_per_tp_rank;

            let ep_start = ep_rank * experts_per_ep_rank;
            let ep_end = ep_start + experts_per_ep_rank;

            let pp_start = pp_rank * layers_per_pp_rank;
            let pp_end = pp_start + layers_per_pp_rank;

            placements.push(RankPlacement {
                global_rank,
                tp_rank,
                ep_rank,
                pp_rank,
                kv_head_start,
                kv_head_end,
                ep_start,
                ep_end,
                pp_start,
                pp_end,
            });
        }

        Ok(Self {
            spec,
            world_size,
            kv_heads_per_tp_rank,
            experts_per_ep_rank,
            layers_per_pp_rank,
            kv_bandwidth_floor_bytes_per_sec,
            placements,
        })
    }

    /// Original validated topology specification.
    #[must_use]
    pub const fn spec(&self) -> ClusterTopologySpec {
        self.spec
    }

    /// Total number of ranks (`tp_size * ep_size * pp_size`).
    #[must_use]
    pub const fn world_size(&self) -> usize {
        self.world_size
    }

    /// Number of KV heads owned by each TP rank.
    #[must_use]
    pub const fn kv_heads_per_tp_rank(&self) -> usize {
        self.kv_heads_per_tp_rank
    }

    /// Number of routed MoE experts owned by each EP rank (`0` for dense models).
    #[must_use]
    pub const fn experts_per_ep_rank(&self) -> usize {
        self.experts_per_ep_rank
    }

    /// Number of transformer layers owned by each PP stage.
    #[must_use]
    pub const fn layers_per_pp_rank(&self) -> usize {
        self.layers_per_pp_rank
    }

    /// Estimated conservative P2P/RDMA KV-transfer bandwidth floor in bytes/sec.
    #[must_use]
    pub const fn kv_bandwidth_floor_bytes_per_sec(&self) -> u64 {
        self.kv_bandwidth_floor_bytes_per_sec
    }

    /// Estimated conservative P2P/RDMA KV-transfer bandwidth floor in decimal GB/s.
    #[must_use]
    pub fn kv_bandwidth_floor_gbps(&self) -> f64 {
        self.kv_bandwidth_floor_bytes_per_sec as f64 / 1_000_000_000.0
    }

    /// Slice of all per-rank placements ordered by `global_rank`.
    #[must_use]
    pub fn placements(&self) -> &[RankPlacement] {
        &self.placements
    }

    /// Placement descriptor for `global_rank`, or `None` if out of range.
    #[must_use]
    pub fn placement(&self, global_rank: usize) -> Option<&RankPlacement> {
        self.placements.get(global_rank)
    }

    /// Half-open `(ep_start, ep_end)` expert range owned by `global_rank`.
    #[must_use]
    pub fn expert_range_for_rank(&self, global_rank: usize) -> Option<(usize, usize)> {
        self.placement(global_rank).map(|p| (p.ep_start, p.ep_end))
    }

    /// Half-open `(pp_start, pp_end)` layer range owned by `global_rank`.
    #[must_use]
    pub fn layer_range_for_rank(&self, global_rank: usize) -> Option<(usize, usize)> {
        self.placement(global_rank).map(|p| (p.pp_start, p.pp_end))
    }

    /// Half-open `(kv_head_start, kv_head_end)` KV-head range owned by `global_rank`.
    #[must_use]
    pub fn kv_head_range_for_rank(&self, global_rank: usize) -> Option<(usize, usize)> {
        self.placement(global_rank)
            .map(|p| (p.kv_head_start, p.kv_head_end))
    }
}

/// Deterministic, 256-byte-aligned KV-block handoff descriptor between a
/// `Prefill` rank and a `Decode` rank.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KvHandoffTicket {
    /// Monotonic or caller-assigned request/session identifier.
    pub session_id: u64,
    /// Pool ID of the source [`NodeRole::Prefill`] pool.
    pub prefill_pool_id: u32,
    /// Pool ID of the destination [`NodeRole::Decode`] pool.
    pub decode_pool_id: u32,
    /// Source global rank within the prefill pool.
    pub prefill_rank: usize,
    /// Destination global rank within the decode pool.
    pub decode_rank: usize,
    /// Ordered physical KV-cache block IDs to transfer.
    pub kv_block_ids: Vec<u32>,
    /// Byte size of each KV block (guaranteed non-zero multiple of 256).
    pub kv_bytes_per_block: usize,
    /// Total payload size in bytes (`kv_block_ids.len() * kv_bytes_per_block`).
    pub total_transfer_bytes: u64,
    /// Conservative upper-bound transfer time in microseconds based on the
    /// bottleneck interconnect bandwidth floor.
    pub estimated_transfer_us: u64,
    /// Deterministic 64-bit FNV-1a checksum over all ticket fields.
    pub checksum_u64: u64,
}

impl KvHandoffTicket {
    /// Recomputes the deterministic 64-bit checksum and verifies it matches
    /// [`Self::checksum_u64`].
    #[must_use]
    pub fn verify_checksum(&self) -> bool {
        self.checksum_u64 == compute_ticket_checksum(self)
    }
}

/// Validated Disaggregated Prefill-Decode KV handoff plan.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "RawKvHandoffPlan")]
pub struct KvHandoffPlan {
    ticket: KvHandoffTicket,
    effective_bandwidth_bytes_per_sec: u64,
}

#[derive(Deserialize)]
struct RawKvHandoffPlan {
    ticket: KvHandoffTicket,
    effective_bandwidth_bytes_per_sec: u64,
}

impl TryFrom<RawKvHandoffPlan> for KvHandoffPlan {
    type Error = String;

    fn try_from(raw: RawKvHandoffPlan) -> Result<Self, Self::Error> {
        if raw.effective_bandwidth_bytes_per_sec == 0 {
            return Err("effective_bandwidth_bytes_per_sec must be >= 1".to_string());
        }
        if raw.ticket.kv_block_ids.is_empty() {
            return Err(ClusterPlanError::EmptyKvBlockList.to_string());
        }
        if raw.ticket.kv_bytes_per_block == 0
            || !raw
                .ticket
                .kv_bytes_per_block
                .is_multiple_of(KV_HANDOFF_ALIGNMENT_BYTES)
        {
            return Err(ClusterPlanError::MisalignedKvBlockSize {
                kv_bytes_per_block: raw.ticket.kv_bytes_per_block,
                required_alignment: KV_HANDOFF_ALIGNMENT_BYTES,
            }
            .to_string());
        }
        let expected_total = u64::try_from(raw.ticket.kv_block_ids.len())
            .ok()
            .and_then(|n| {
                u64::try_from(raw.ticket.kv_bytes_per_block)
                    .ok()
                    .and_then(|b| n.checked_mul(b))
            })
            .ok_or_else(|| {
                ClusterPlanError::TransferBytesOverflow {
                    num_blocks: raw.ticket.kv_block_ids.len(),
                    kv_bytes_per_block: raw.ticket.kv_bytes_per_block,
                }
                .to_string()
            })?;
        if raw.ticket.total_transfer_bytes != expected_total {
            return Err("deserialized KvHandoffPlan total_transfer_bytes mismatch".to_string());
        }
        let expected_us_u128 = u128::from(expected_total)
            .saturating_mul(1_000_000)
            .div_ceil(u128::from(raw.effective_bandwidth_bytes_per_sec));
        let expected_us = u64::try_from(expected_us_u128).unwrap_or(u64::MAX);
        if raw.ticket.estimated_transfer_us != expected_us {
            return Err("deserialized KvHandoffPlan estimated_transfer_us mismatch".to_string());
        }
        if !raw.ticket.verify_checksum() {
            return Err("deserialized KvHandoffPlan checksum verification failed".to_string());
        }
        Ok(Self {
            ticket: raw.ticket,
            effective_bandwidth_bytes_per_sec: raw.effective_bandwidth_bytes_per_sec,
        })
    }
}

impl KvHandoffPlan {
    /// Validates roles, rank bounds, block count, and 256-byte alignment, then
    /// builds a deterministic [`KvHandoffPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`ClusterPlanError`] if:
    /// - `prefill_plan` is not [`NodeRole::Prefill`] or `decode_plan` is not
    ///   [`NodeRole::Decode`] (rejecting `Prefill -> Prefill`,
    ///   `Decode -> Decode`, `Decode -> Prefill`, or `Unified` endpoints).
    /// - `prefill_rank` or `decode_rank` is out of bounds for its plan.
    /// - `kv_block_ids` is empty.
    /// - `kv_bytes_per_block` is zero or not a multiple of
    ///   [`KV_HANDOFF_ALIGNMENT_BYTES`] (256).
    /// - `kv_block_ids.len() * kv_bytes_per_block` overflows `u64`.
    pub fn try_build(
        prefill_plan: &ClusterTopologyPlan,
        decode_plan: &ClusterTopologyPlan,
        session_id: u64,
        prefill_rank: usize,
        decode_rank: usize,
        kv_block_ids: Vec<u32>,
        kv_bytes_per_block: usize,
    ) -> Result<Self, ClusterPlanError> {
        let source_role = prefill_plan.spec().role;
        let dest_role = decode_plan.spec().role;

        let (prefill_pool_id, decode_pool_id) = match (source_role, dest_role) {
            (
                NodeRole::Prefill {
                    pool_id: prefill_pool_id,
                },
                NodeRole::Decode {
                    pool_id: decode_pool_id,
                },
            ) => (prefill_pool_id, decode_pool_id),
            _ => {
                return Err(ClusterPlanError::InvalidHandoffRoles {
                    source: source_role,
                    destination: dest_role,
                });
            }
        };

        if prefill_rank >= prefill_plan.world_size() {
            return Err(ClusterPlanError::RankOutOfRange {
                rank: prefill_rank,
                world_size: prefill_plan.world_size(),
            });
        }
        if decode_rank >= decode_plan.world_size() {
            return Err(ClusterPlanError::RankOutOfRange {
                rank: decode_rank,
                world_size: decode_plan.world_size(),
            });
        }

        if kv_block_ids.is_empty() {
            return Err(ClusterPlanError::EmptyKvBlockList);
        }

        if kv_bytes_per_block == 0 || !kv_bytes_per_block.is_multiple_of(KV_HANDOFF_ALIGNMENT_BYTES)
        {
            return Err(ClusterPlanError::MisalignedKvBlockSize {
                kv_bytes_per_block,
                required_alignment: KV_HANDOFF_ALIGNMENT_BYTES,
            });
        }

        let num_blocks_u64 = u64::try_from(kv_block_ids.len()).map_err(|_| {
            ClusterPlanError::TransferBytesOverflow {
                num_blocks: kv_block_ids.len(),
                kv_bytes_per_block,
            }
        })?;
        let block_bytes_u64 = u64::try_from(kv_bytes_per_block).map_err(|_| {
            ClusterPlanError::TransferBytesOverflow {
                num_blocks: kv_block_ids.len(),
                kv_bytes_per_block,
            }
        })?;
        let total_transfer_bytes = num_blocks_u64.checked_mul(block_bytes_u64).ok_or(
            ClusterPlanError::TransferBytesOverflow {
                num_blocks: kv_block_ids.len(),
                kv_bytes_per_block,
            },
        )?;

        let effective_bandwidth_bytes_per_sec = prefill_plan
            .kv_bandwidth_floor_bytes_per_sec()
            .min(decode_plan.kv_bandwidth_floor_bytes_per_sec());
        if effective_bandwidth_bytes_per_sec == 0 {
            return Err(ClusterPlanError::ZeroDimension {
                name: "kv_bandwidth_floor_bytes_per_sec",
            });
        }

        let estimated_transfer_us_u128 = u128::from(total_transfer_bytes)
            .saturating_mul(1_000_000)
            .div_ceil(u128::from(effective_bandwidth_bytes_per_sec));
        let estimated_transfer_us = u64::try_from(estimated_transfer_us_u128).unwrap_or(u64::MAX);

        let mut ticket = KvHandoffTicket {
            session_id,
            prefill_pool_id,
            decode_pool_id,
            prefill_rank,
            decode_rank,
            kv_block_ids,
            kv_bytes_per_block,
            total_transfer_bytes,
            estimated_transfer_us,
            checksum_u64: 0,
        };
        ticket.checksum_u64 = compute_ticket_checksum(&ticket);

        Ok(Self {
            ticket,
            effective_bandwidth_bytes_per_sec,
        })
    }

    /// Borrowed handoff ticket descriptor.
    #[must_use]
    pub const fn ticket(&self) -> &KvHandoffTicket {
        &self.ticket
    }

    /// Consumes the plan and returns the owned [`KvHandoffTicket`].
    #[must_use]
    pub fn into_ticket(self) -> KvHandoffTicket {
        self.ticket
    }

    /// Bottleneck interconnect bandwidth floor in bytes/sec.
    #[must_use]
    pub const fn effective_bandwidth_bytes_per_sec(&self) -> u64 {
        self.effective_bandwidth_bytes_per_sec
    }

    /// Bottleneck interconnect bandwidth floor in decimal GB/s.
    #[must_use]
    pub fn effective_bandwidth_gbps(&self) -> f64 {
        self.effective_bandwidth_bytes_per_sec as f64 / 1_000_000_000.0
    }
}

fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    hash
}

fn compute_ticket_checksum(ticket: &KvHandoffTicket) -> u64 {
    let mut h = FNV1A_OFFSET_BASIS;
    h = fnv1a_update(h, TICKET_CHECKSUM_DOMAIN);
    h = fnv1a_update(h, &ticket.session_id.to_le_bytes());
    h = fnv1a_update(h, &ticket.prefill_pool_id.to_le_bytes());
    h = fnv1a_update(h, &ticket.decode_pool_id.to_le_bytes());
    h = fnv1a_update(h, &(ticket.prefill_rank as u64).to_le_bytes());
    h = fnv1a_update(h, &(ticket.decode_rank as u64).to_le_bytes());
    h = fnv1a_update(h, &(ticket.kv_bytes_per_block as u64).to_le_bytes());
    h = fnv1a_update(h, &ticket.total_transfer_bytes.to_le_bytes());
    h = fnv1a_update(h, &ticket.estimated_transfer_us.to_le_bytes());
    h = fnv1a_update(h, &(ticket.kv_block_ids.len() as u64).to_le_bytes());
    for &block_id in &ticket.kv_block_ids {
        h = fnv1a_update(h, &block_id.to_le_bytes());
    }
    h
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<NodeRole>();
    assert_send_sync::<InterconnectKind>();
    assert_send_sync::<ClusterTopologySpec>();
    assert_send_sync::<RankPlacement>();
    assert_send_sync::<ClusterTopologyPlan>();
    assert_send_sync::<KvHandoffTicket>();
    assert_send_sync::<KvHandoffPlan>();
    assert_send_sync::<ClusterPlanError>();
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_node_gb10_uma_topology() {
        let spec = ClusterTopologySpec {
            tp_size: 1,
            ep_size: 1,
            pp_size: 1,
            num_layers: 64,
            num_experts: 0,
            num_kv_heads: 8,
            interconnect: InterconnectKind::UmaSingleNode,
            role: NodeRole::Unified,
        };

        let plan = ClusterTopologyPlan::try_new(spec).expect("valid GB10 UMA spec");
        assert_eq!(plan.world_size(), 1);
        assert_eq!(plan.kv_heads_per_tp_rank(), 8);
        assert_eq!(plan.experts_per_ep_rank(), 0);
        assert_eq!(plan.layers_per_pp_rank(), 64);
        assert_eq!(
            plan.kv_bandwidth_floor_bytes_per_sec(),
            UMA_BANDWIDTH_FLOOR_BYTES_PER_SEC
        );
        assert_eq!(plan.kv_head_range_for_rank(0), Some((0, 8)));
        assert_eq!(plan.expert_range_for_rank(0), Some((0, 0)));
        assert_eq!(plan.layer_range_for_rank(0), Some((0, 64)));
        assert_eq!(plan.placement(1), None);
    }

    #[test]
    fn tp4_nvlink_p2p_topology() {
        let spec = ClusterTopologySpec {
            tp_size: 4,
            ep_size: 1,
            pp_size: 1,
            num_layers: 80,
            num_experts: 0,
            num_kv_heads: 8,
            interconnect: InterconnectKind::NvLinkP2p,
            role: NodeRole::Unified,
        };

        let plan = ClusterTopologyPlan::try_new(spec).expect("valid TP4 NVLink spec");
        assert_eq!(plan.world_size(), 4);
        assert_eq!(plan.kv_heads_per_tp_rank(), 2);
        assert_eq!(
            plan.kv_bandwidth_floor_bytes_per_sec(),
            NVLINK_P2P_BANDWIDTH_FLOOR_BYTES_PER_SEC
        );
        assert!((plan.kv_bandwidth_floor_gbps() - 400.0).abs() < f64::EPSILON);

        for rank in 0..4 {
            assert_eq!(
                plan.kv_head_range_for_rank(rank),
                Some((rank * 2, (rank + 1) * 2))
            );
            assert_eq!(plan.expert_range_for_rank(rank), Some((0, 0)));
            assert_eq!(plan.layer_range_for_rank(rank), Some((0, 80)));
        }
    }

    #[test]
    fn tp2_ep4_moe_512e_sharding() {
        let spec = ClusterTopologySpec {
            tp_size: 2,
            ep_size: 4,
            pp_size: 1,
            num_layers: 60,
            num_experts: 512,
            num_kv_heads: 8,
            interconnect: InterconnectKind::NvLinkP2p,
            role: NodeRole::Decode { pool_id: 7 },
        };

        let plan = ClusterTopologyPlan::try_new(spec).expect("valid TP2xEP4 512E MoE spec");
        assert_eq!(plan.world_size(), 8);
        assert_eq!(plan.kv_heads_per_tp_rank(), 4);
        assert_eq!(plan.experts_per_ep_rank(), 128);
        assert_eq!(plan.layers_per_pp_rank(), 60);

        for ep in 0..4 {
            for tp in 0..2 {
                let rank = ep * 2 + tp;
                let placement = plan.placement(rank).expect("rank within world_size");
                assert_eq!(placement.tp_rank, tp);
                assert_eq!(placement.ep_rank, ep);
                assert_eq!(placement.pp_rank, 0);
                assert_eq!(
                    (placement.kv_head_start, placement.kv_head_end),
                    (tp * 4, (tp + 1) * 4)
                );
                assert_eq!(
                    (placement.ep_start, placement.ep_end),
                    (ep * 128, (ep + 1) * 128)
                );
                assert_eq!((placement.pp_start, placement.pp_end), (0, 60));
            }
        }
    }

    #[test]
    fn pp2_pipeline_split() {
        let spec = ClusterTopologySpec {
            tp_size: 1,
            ep_size: 1,
            pp_size: 2,
            num_layers: 64,
            num_experts: 0,
            num_kv_heads: 8,
            interconnect: InterconnectKind::RoceRdma,
            role: NodeRole::Prefill { pool_id: 1 },
        };

        let plan = ClusterTopologyPlan::try_new(spec).expect("valid PP2 RoCE spec");
        assert_eq!(plan.world_size(), 2);
        assert_eq!(plan.layers_per_pp_rank(), 32);
        assert_eq!(
            plan.kv_bandwidth_floor_bytes_per_sec(),
            ROCE_RDMA_BANDWIDTH_FLOOR_BYTES_PER_SEC
        );
        assert_eq!(plan.layer_range_for_rank(0), Some((0, 32)));
        assert_eq!(plan.layer_range_for_rank(1), Some((32, 64)));
    }

    #[test]
    fn invalid_divisibility_and_zero_dimensions_fail_closed() {
        let base = ClusterTopologySpec {
            tp_size: 2,
            ep_size: 2,
            pp_size: 2,
            num_layers: 64,
            num_experts: 128,
            num_kv_heads: 8,
            interconnect: InterconnectKind::NvLinkP2p,
            role: NodeRole::Unified,
        };

        assert_eq!(
            ClusterTopologyPlan::try_new(ClusterTopologySpec { tp_size: 0, ..base }),
            Err(ClusterPlanError::ZeroDimension { name: "tp_size" })
        );
        assert_eq!(
            ClusterTopologyPlan::try_new(ClusterTopologySpec { ep_size: 0, ..base }),
            Err(ClusterPlanError::ZeroDimension { name: "ep_size" })
        );
        assert_eq!(
            ClusterTopologyPlan::try_new(ClusterTopologySpec { pp_size: 0, ..base }),
            Err(ClusterPlanError::ZeroDimension { name: "pp_size" })
        );
        assert_eq!(
            ClusterTopologyPlan::try_new(ClusterTopologySpec {
                num_layers: 0,
                ..base
            }),
            Err(ClusterPlanError::ZeroDimension { name: "num_layers" })
        );
        assert_eq!(
            ClusterTopologyPlan::try_new(ClusterTopologySpec {
                num_kv_heads: 0,
                ..base
            }),
            Err(ClusterPlanError::ZeroDimension {
                name: "num_kv_heads"
            })
        );
        assert_eq!(
            ClusterTopologyPlan::try_new(ClusterTopologySpec {
                tp_size: 3,
                num_kv_heads: 8,
                ..base
            }),
            Err(ClusterPlanError::KvHeadsNotDivisible {
                num_kv_heads: 8,
                tp_size: 3,
            })
        );
        assert_eq!(
            ClusterTopologyPlan::try_new(ClusterTopologySpec {
                ep_size: 3,
                num_experts: 128,
                ..base
            }),
            Err(ClusterPlanError::ExpertsNotDivisible {
                num_experts: 128,
                ep_size: 3,
            })
        );
        assert_eq!(
            ClusterTopologyPlan::try_new(ClusterTopologySpec {
                ep_size: 2,
                num_experts: 0,
                ..base
            }),
            Err(ClusterPlanError::ExpertParallelWithoutExperts { ep_size: 2 })
        );
        assert_eq!(
            ClusterTopologyPlan::try_new(ClusterTopologySpec {
                pp_size: 3,
                num_layers: 64,
                ..base
            }),
            Err(ClusterPlanError::LayersNotDivisible {
                num_layers: 64,
                pp_size: 3,
            })
        );
    }

    #[test]
    fn prefill_to_decode_kv_handoff_valid_and_checksum_stable() {
        let prefill = ClusterTopologyPlan::try_new(ClusterTopologySpec {
            tp_size: 2,
            ep_size: 1,
            pp_size: 1,
            num_layers: 64,
            num_experts: 0,
            num_kv_heads: 8,
            interconnect: InterconnectKind::RoceRdma,
            role: NodeRole::Prefill { pool_id: 10 },
        })
        .expect("valid prefill plan");

        let decode = ClusterTopologyPlan::try_new(ClusterTopologySpec {
            tp_size: 4,
            ep_size: 1,
            pp_size: 1,
            num_layers: 64,
            num_experts: 0,
            num_kv_heads: 8,
            interconnect: InterconnectKind::NvLinkP2p,
            role: NodeRole::Decode { pool_id: 20 },
        })
        .expect("valid decode plan");

        let block_ids = vec![3, 17, 42, 99];
        let kv_bytes_per_block = 64 * 1024; // 64 KiB (256-byte aligned)

        let plan_a = KvHandoffPlan::try_build(
            &prefill,
            &decode,
            1_000_001,
            1,
            3,
            block_ids.clone(),
            kv_bytes_per_block,
        )
        .expect("valid PD handoff");

        let plan_b = KvHandoffPlan::try_build(
            &prefill,
            &decode,
            1_000_001,
            1,
            3,
            block_ids,
            kv_bytes_per_block,
        )
        .expect("deterministic repeat build");

        let ticket = plan_a.ticket();
        assert_eq!(ticket.session_id, 1_000_001);
        assert_eq!(ticket.prefill_pool_id, 10);
        assert_eq!(ticket.decode_pool_id, 20);
        assert_eq!(ticket.prefill_rank, 1);
        assert_eq!(ticket.decode_rank, 3);
        assert_eq!(ticket.total_transfer_bytes, 4 * 64 * 1024);
        assert_eq!(
            plan_a.effective_bandwidth_bytes_per_sec(),
            ROCE_RDMA_BANDWIDTH_FLOOR_BYTES_PER_SEC
        );
        // 262,144 bytes / 45 GB/s = 5.825 us -> ceil = 6 us.
        assert_eq!(ticket.estimated_transfer_us, 6);
        assert!(ticket.verify_checksum());
        assert_eq!(ticket.checksum_u64, plan_b.ticket().checksum_u64);

        // Mutating any field invalidates the checksum.
        let mut tampered = ticket.clone();
        tampered.kv_block_ids[0] = 4;
        assert!(!tampered.verify_checksum());
    }

    #[test]
    fn kv_handoff_rejects_misaligned_and_empty_blocks() {
        let prefill = ClusterTopologyPlan::try_new(ClusterTopologySpec {
            tp_size: 1,
            ep_size: 1,
            pp_size: 1,
            num_layers: 32,
            num_experts: 0,
            num_kv_heads: 8,
            interconnect: InterconnectKind::RoceRdma,
            role: NodeRole::Prefill { pool_id: 1 },
        })
        .expect("valid prefill plan");

        let decode = ClusterTopologyPlan::try_new(ClusterTopologySpec {
            tp_size: 1,
            ep_size: 1,
            pp_size: 1,
            num_layers: 32,
            num_experts: 0,
            num_kv_heads: 8,
            interconnect: InterconnectKind::RoceRdma,
            role: NodeRole::Decode { pool_id: 2 },
        })
        .expect("valid decode plan");

        assert_eq!(
            KvHandoffPlan::try_build(&prefill, &decode, 1, 0, 0, vec![], 4096),
            Err(ClusterPlanError::EmptyKvBlockList)
        );
        assert_eq!(
            KvHandoffPlan::try_build(&prefill, &decode, 1, 0, 0, vec![0], 0),
            Err(ClusterPlanError::MisalignedKvBlockSize {
                kv_bytes_per_block: 0,
                required_alignment: KV_HANDOFF_ALIGNMENT_BYTES,
            })
        );
        assert_eq!(
            KvHandoffPlan::try_build(&prefill, &decode, 1, 0, 0, vec![0], 128),
            Err(ClusterPlanError::MisalignedKvBlockSize {
                kv_bytes_per_block: 128,
                required_alignment: KV_HANDOFF_ALIGNMENT_BYTES,
            })
        );
        assert_eq!(
            KvHandoffPlan::try_build(&prefill, &decode, 1, 0, 0, vec![0], 300),
            Err(ClusterPlanError::MisalignedKvBlockSize {
                kv_bytes_per_block: 300,
                required_alignment: KV_HANDOFF_ALIGNMENT_BYTES,
            })
        );
    }

    #[test]
    fn kv_handoff_rejects_same_role_mismatches_and_oob_ranks() {
        let make_plan = |role: NodeRole| {
            ClusterTopologyPlan::try_new(ClusterTopologySpec {
                tp_size: 2,
                ep_size: 1,
                pp_size: 1,
                num_layers: 32,
                num_experts: 0,
                num_kv_heads: 8,
                interconnect: InterconnectKind::TcpFallback,
                role,
            })
            .expect("valid topology")
        };

        let prefill_a = make_plan(NodeRole::Prefill { pool_id: 1 });
        let prefill_b = make_plan(NodeRole::Prefill { pool_id: 2 });
        let decode_a = make_plan(NodeRole::Decode { pool_id: 3 });
        let decode_b = make_plan(NodeRole::Decode { pool_id: 4 });
        let unified = make_plan(NodeRole::Unified);

        // Prefill -> Prefill rejected
        assert_eq!(
            KvHandoffPlan::try_build(&prefill_a, &prefill_b, 1, 0, 0, vec![1], 256),
            Err(ClusterPlanError::InvalidHandoffRoles {
                source: NodeRole::Prefill { pool_id: 1 },
                destination: NodeRole::Prefill { pool_id: 2 },
            })
        );

        // Decode -> Decode rejected
        assert_eq!(
            KvHandoffPlan::try_build(&decode_a, &decode_b, 1, 0, 0, vec![1], 256),
            Err(ClusterPlanError::InvalidHandoffRoles {
                source: NodeRole::Decode { pool_id: 3 },
                destination: NodeRole::Decode { pool_id: 4 },
            })
        );

        // Decode -> Prefill reversed direction rejected
        assert_eq!(
            KvHandoffPlan::try_build(&decode_a, &prefill_a, 1, 0, 0, vec![1], 256),
            Err(ClusterPlanError::InvalidHandoffRoles {
                source: NodeRole::Decode { pool_id: 3 },
                destination: NodeRole::Prefill { pool_id: 1 },
            })
        );

        // Unified endpoints rejected
        assert_eq!(
            KvHandoffPlan::try_build(&unified, &decode_a, 1, 0, 0, vec![1], 256),
            Err(ClusterPlanError::InvalidHandoffRoles {
                source: NodeRole::Unified,
                destination: NodeRole::Decode { pool_id: 3 },
            })
        );

        // Out-of-bounds ranks rejected
        assert_eq!(
            KvHandoffPlan::try_build(&prefill_a, &decode_a, 1, 2, 0, vec![1], 256),
            Err(ClusterPlanError::RankOutOfRange {
                rank: 2,
                world_size: 2,
            })
        );
        assert_eq!(
            KvHandoffPlan::try_build(&prefill_a, &decode_a, 1, 0, 2, vec![1], 256),
            Err(ClusterPlanError::RankOutOfRange {
                rank: 2,
                world_size: 2,
            })
        );
    }

    #[test]
    fn huge_world_size_returns_err_and_deserialize_enforces_invariants() {
        // Witness (a): world_size = 1 << 60 previously panicked in Vec::with_capacity.
        let huge = ClusterTopologySpec {
            tp_size: 1usize << 60,
            ep_size: 1,
            pp_size: 1,
            num_layers: 1,
            num_experts: 0,
            num_kv_heads: 1usize << 60,
            interconnect: InterconnectKind::NvLinkP2p,
            role: NodeRole::Unified,
        };
        assert_eq!(
            ClusterTopologyPlan::try_new(huge),
            Err(ClusterPlanError::WorldSizeOverflow {
                tp_size: 1usize << 60,
                ep_size: 1,
                pp_size: 1,
            })
        );

        // Witness (b): deserializing tampered JSON with kv_bandwidth_floor_bytes_per_sec = 0
        // must fail closed instead of constructing an invalid plan that panics in div_ceil(0).
        let valid_prefill = ClusterTopologyPlan::try_new(ClusterTopologySpec {
            tp_size: 1,
            ep_size: 1,
            pp_size: 1,
            num_layers: 32,
            num_experts: 0,
            num_kv_heads: 8,
            interconnect: InterconnectKind::RoceRdma,
            role: NodeRole::Prefill { pool_id: 1 },
        })
        .unwrap();
        let valid_json = serde_json::to_string(&valid_prefill).unwrap();
        let roundtrip: ClusterTopologyPlan = serde_json::from_str(&valid_json).unwrap();
        assert_eq!(roundtrip, valid_prefill);

        let mut tampered_val: serde_json::Value = serde_json::from_str(&valid_json).unwrap();
        tampered_val["kv_bandwidth_floor_bytes_per_sec"] = serde_json::json!(0);
        let tampered_res: Result<ClusterTopologyPlan, _> = serde_json::from_value(tampered_val);
        assert!(tampered_res.is_err());

        // Same for KvHandoffPlan: round-trip succeeds, tampered bandwidth=0 or checksum fails.
        let valid_decode = ClusterTopologyPlan::try_new(ClusterTopologySpec {
            tp_size: 1,
            ep_size: 1,
            pp_size: 1,
            num_layers: 32,
            num_experts: 0,
            num_kv_heads: 8,
            interconnect: InterconnectKind::RoceRdma,
            role: NodeRole::Decode { pool_id: 2 },
        })
        .unwrap();
        let handoff =
            KvHandoffPlan::try_build(&valid_prefill, &valid_decode, 7, 0, 0, vec![1], 256).unwrap();
        let handoff_json = serde_json::to_string(&handoff).unwrap();
        let handoff_rt: KvHandoffPlan = serde_json::from_str(&handoff_json).unwrap();
        assert_eq!(handoff_rt, handoff);

        let mut tampered_handoff: serde_json::Value = serde_json::from_str(&handoff_json).unwrap();
        tampered_handoff["effective_bandwidth_bytes_per_sec"] = serde_json::json!(0);
        assert!(serde_json::from_value::<KvHandoffPlan>(tampered_handoff).is_err());
    }
}
