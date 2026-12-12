// SPDX-License-Identifier: AGPL-3.0-only

//! Owning single-sequence GLM-5.3 EXL3 target used to qualify DFlash2.

use std::path::Path;
use std::sync::{
    Mutex,
    atomic::{AtomicBool, Ordering},
};

use anyhow::{Context, Result, bail, ensure};
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kernel_args::KernelLaunch;

use crate::layers::ops::Glm53VisionPlan;
use crate::layers::ops::{
    GLM53_EXL3_MAX_WIDE_ROWS, GgmlIqBuffer, Glm53Exl3Buffer, Glm53Exl3MoePointerTables,
    Glm53Exl3RoutePolicy, glm53_layer_major_prefill_active,
};
use crate::layers::{
    Glm53MoeOverlap, Glm53TargetGeometry, Glm53TargetSchedule, forward_glm53_exl3_image,
};
use crate::weight_loader::{
    Glm53Exl3DeviceStore, Glm53Exl3FfnWeights, Glm53Exl3Linear, Glm53Exl3NativeDtype,
    Glm53Exl3NativeStore, Glm53Exl3TargetWeights, Glm53Exl3VisionCatalog,
};

use super::arena::Glm53ArenaPlan;
use super::capture_slots::Glm53CaptureSlots;
use super::dflash2_runtime::Glm53Dflash2Runtime;
use super::dispatch::{
    Glm53AttentionBinding, Glm53Dispatcher, Glm53Exl3DispatcherKernels, Glm53LayerHyperOperands,
};
use super::dsa_attention::{Glm53DsaCacheSlots, Glm53DsaLayerGeometry};
use super::kda_attention::Glm53KdaConvSlots;
use super::kda_state_binding::Glm53KdaScratchState;
use super::owned_verify_readback::OwnedReadback;
use super::partial_replay::PartialReplaySetting;
use super::phase_timing::{HostClock, Phase, PhaseRecorder, TimingContext, TimingSetting};
use super::prefill_capture_owner::CaptureBankOwner;
use super::prefill_owner_exl3::PreparedOwner;
use super::target_model::{Glm53AdmissionScope, Glm53Model};
use super::verify_policy_binding::VerifyBindingOwner;
use super::walk_scratch::{Glm53WalkScratch, Glm53WideExtent};
use super::workspace_binding::Glm53BoundWorkspace;

const VOCAB: u32 = 154_880;
const HIDDEN: u32 = 4_096;
const DFLASH2_MAX_ROWS: usize = 8;
const DFLASH2_ARGMAX_INDEX_BYTES: usize = DFLASH2_MAX_ROWS * size_of::<u32>();
const DFLASH2_ARGMAX_VALUE_BYTES: usize = DFLASH2_MAX_ROWS * size_of::<f32>();
const DFLASH2_ARGMAX_BYTES: usize = DFLASH2_ARGMAX_INDEX_BYTES + DFLASH2_ARGMAX_VALUE_BYTES;

#[path = "dsa_verify_execution.rs"]
mod dsa_verify_execution;
#[path = "target_dflash2_probe.rs"]
mod target_dflash2_probe;
#[path = "target_partial_replay.rs"]
mod target_partial_replay;
#[path = "target_policy_binding.rs"]
mod target_policy_binding;
#[path = "target_policy_readback.rs"]
mod target_policy_readback;
#[path = "target_prefill_capture_exl3.rs"]
mod target_prefill_capture_exl3;
#[path = "target_prefill_exl3.rs"]
mod target_prefill_exl3;
#[path = "target_staged_exl3.rs"]
mod target_staged_exl3;
#[path = "target_state_probe.rs"]
mod target_state_probe;
pub use target_state_probe::{Glm53StateProbe, StateProbeDescriptor, StateProbeRegion};
#[path = "target_vision_exl3.rs"]
mod target_vision_exl3;

fn dflash2_device_argmax_enabled_from(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("1") => Ok(true),
        Some("0") => Ok(false),
        Some(value) => bail!(
            "ATLAS_GLM53_DFLASH2_DEVICE_ARGMAX must be absent or exactly 0 or 1; got {value:?}"
        ),
    }
}

fn dflash2_device_argmax_enabled() -> Result<bool> {
    match std::env::var("ATLAS_GLM53_DFLASH2_DEVICE_ARGMAX") {
        Ok(value) => dflash2_device_argmax_enabled_from(Some(&value)),
        Err(std::env::VarError::NotPresent) => dflash2_device_argmax_enabled_from(None),
        Err(error @ std::env::VarError::NotUnicode(_)) => {
            bail!("ATLAS_GLM53_DFLASH2_DEVICE_ARGMAX must be valid UTF-8: {error}")
        }
    }
}

struct WalkState {
    position: u32,
    nonce: u64,
    generation: u64,
    poisoned_stream: Option<u64>,
}

struct SlotState {
    live: bool,
    position: u32,
    nonce: u64,
    generation: u64,
    poisoned_stream: Option<u64>,
}

struct SlotBuffers {
    kda_states: Vec<Glm53KdaScratchState>,
    kda_conv: Vec<Glm53KdaConvSlots>,
    dsa_cache: Vec<Glm53DsaCacheSlots>,
}

#[derive(Clone, Copy)]
enum WalkInput {
    Token(u32),
    ExternalEmbedding(DevicePtr),
}

fn external_embedding_rows(embeddings: Glm53Exl3Buffer) -> Result<usize> {
    let row_bytes = HIDDEN as usize * 2;
    ensure!(
        embeddings.ptr != DevicePtr::NULL
            && embeddings.bytes != 0
            && embeddings.bytes.is_multiple_of(row_bytes),
        "GLM EXL3 external embeddings must be nonempty BF16 H4096 rows"
    );
    Ok(embeddings.bytes / row_bytes)
}

#[must_use = "GLM EXL3 model owns device stores and requires explicit free"]
pub struct Glm53Exl3Model {
    gpu: std::sync::Arc<dyn GpuBackend>,
    weights: Glm53Exl3TargetWeights,
    native_store: Glm53Exl3NativeStore,
    device_store: Glm53Exl3DeviceStore,
    arena: DevicePtr,
    wide_workspace_allocation: DevicePtr,
    wide_workspace_bytes: usize,
    scratch_allocation: DevicePtr,
    scratch_bytes: usize,
    moe_tables_allocation: DevicePtr,
    moe_tables: Vec<Option<Glm53Exl3MoePointerTables>>,
    scratch: Glm53WalkScratch,
    captures: Glm53CaptureSlots,
    hyper: Vec<Glm53LayerHyperOperands>,
    kda_states: Vec<Glm53KdaScratchState>,
    kda_conv: Vec<Glm53KdaConvSlots>,
    dsa_cache: Vec<Glm53DsaCacheSlots>,
    dsa_verify_backup: Mutex<DevicePtr>,
    schedule: Glm53TargetSchedule,
    logits: DevicePtr,
    logits_rows: usize,
    cached_kernels: Glm53Exl3DispatcherKernels,
    dflash2_argmax_allocation: DevicePtr,
    dflash2_argmax_kernel: KernelHandle,
    dflash2_device_argmax: bool,
    phase_timing: TimingSetting,
    partial_replay: PartialReplaySetting,
    ffn_graphs: super::ffn_graph_runtime::FfnGraphs,
    exl3_prefill_overlap: Option<Glm53MoeOverlap>,
    capacity: u32,
    max_batch: u32,
    plan: Glm53ArenaPlan,
    state: Mutex<WalkState>,
    live_sequence: AtomicBool,
    slot_states: Vec<SlotBuffers>,
    slots: Mutex<Vec<SlotState>>,
    verify_binding_owner: VerifyBindingOwner,
    verify_readback: Mutex<OwnedReadback>,
    vision_catalog: Option<Glm53Exl3VisionCatalog>,
    prepared_vision: Mutex<PreparedOwner>,
    prefill_capture_bank: Mutex<CaptureBankOwner>,
    dflash2: Mutex<Option<Glm53Dflash2Runtime>>,
    /// `ATLAS_GLM53_NEGATIVE_CONTROL=skip-kda-commit`: the admission gate's
    /// deliberately broken arm. Admission refuses while it is set.
    negative_control: bool,
    prefix_commit: Option<super::prefix_commit::PrefixCommitBuffers>,
    prefix_commit_allocation: DevicePtr,
    prefix_kda_kernels: Option<super::kda_attention::Glm53KdaAttentionKernels>,
}

impl Glm53Exl3Model {
    pub fn gpu(&self) -> &dyn GpuBackend {
        self.gpu.as_ref()
    }

    pub fn copy_dflash_capture_row(
        &self,
        row: u32,
        destination: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        self.copy_dflash_capture_rows(row, 1, destination, stream)
    }

    pub fn copy_dflash_capture_rows(
        &self,
        first_row: u32,
        rows: u32,
        destination: DevicePtr,
        stream: u64,
    ) -> Result<()> {
        ensure!(
            destination != DevicePtr::NULL
                && rows != 0
                && first_row.checked_add(rows).is_some_and(|end| end <= 8),
            "GLM DFlash2 capture row batch is invalid"
        );
        for output_row in 0..rows {
            for slot in 0..5u32 {
                let source = self.captures.slot_row(slot, first_row + output_row)?;
                let output_slot = output_row * 5 + slot;
                self.gpu.copy_d2d_async(
                    source.ptr,
                    DevicePtr(destination.0 + u64::from(output_slot) * source.bytes as u64),
                    source.bytes,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    pub fn dflash_lm_head(&self) -> &Glm53Exl3Linear {
        &self.weights.lm_head
    }

    pub fn position(&self) -> u32 {
        self.state.lock().unwrap().position
    }

    pub fn embed_dflash_tokens(
        &self,
        tokens: &[u32],
        destination: GgmlIqBuffer,
        stream: u64,
    ) -> Result<()> {
        let row_bytes = HIDDEN as usize * 2;
        ensure!(
            !tokens.is_empty() && destination.bytes == tokens.len() * row_bytes,
            "GLM DFlash2 embedding batch extent drift"
        );
        for (row, &token) in tokens.iter().enumerate() {
            self.embed(
                token,
                GgmlIqBuffer {
                    ptr: DevicePtr(destination.ptr.0 + (row * row_bytes) as u64),
                    bytes: row_bytes,
                },
                stream,
            )?;
        }
        Ok(())
    }

    pub fn max_batch(&self) -> u32 {
        self.max_batch
    }

    /// Estimate `Glm53WalkScratch` bytes for preflight and preload fit checks
    /// without allocating any GPU memory.
    pub fn estimated_walk_scratch_bytes(positions: u32, is_fq4: bool) -> Result<u64> {
        let route_policy = Glm53Exl3RoutePolicy::parse(
            std::env::var_os("ATLAS_GLM53_EXL3_ROUTE_PRIVATE").as_deref(),
            std::env::var_os("ATLAS_GLM53_EXL3_ROUTE_PRIVATE_PREFILL").as_deref(),
        )?;
        let configured_rows = super::prefill_exl3::configured_layer_major_rows()?;
        let wide_extent = if is_fq4 {
            let layer_major =
                std::env::var("ATLAS_GLM53_LAYER_MAJOR_PREFILL").as_deref() == Ok("1");
            let custom_rows = if layer_major {
                configured_rows.min(2048)
            } else {
                16
            };
            Glm53WideExtent::for_bounded_context(custom_rows, positions)?
        } else {
            Glm53WideExtent::for_rows(configured_rows, positions)?
        };
        Ok(Glm53WalkScratch::required_bytes_with_extent(
            route_policy,
            wide_extent,
        ))
    }

    pub fn new(
        gpu: std::sync::Arc<dyn GpuBackend>,
        device_store: Glm53Exl3DeviceStore,
        native_store: Glm53Exl3NativeStore,
        weights: Glm53Exl3TargetWeights,
        positions: u32,
    ) -> Result<Self> {
        Self::new_inner(
            gpu,
            device_store,
            native_store,
            weights,
            None,
            positions,
            1,
            true,
        )
    }

    pub fn new_fq4(
        gpu: std::sync::Arc<dyn GpuBackend>,
        native_store: Glm53Exl3NativeStore,
        weights: Glm53Exl3TargetWeights,
        positions: u32,
    ) -> Result<Self> {
        Self::new_fq4_batched(gpu, native_store, weights, positions, 1)
    }

    /// Construct a batched GLM-5.3 FluxQuant-4 target owning `max_batch`
    /// (`1..=8`) independent sequence slots inside one checked arena.
    pub fn new_fq4_batched(
        gpu: std::sync::Arc<dyn GpuBackend>,
        native_store: Glm53Exl3NativeStore,
        weights: Glm53Exl3TargetWeights,
        positions: u32,
        max_batch: u32,
    ) -> Result<Self> {
        Self::new_inner(
            gpu,
            Glm53Exl3DeviceStore::empty(),
            native_store,
            weights,
            None,
            positions,
            max_batch,
            false,
        )
    }

    pub fn new_multimodal(
        gpu: std::sync::Arc<dyn GpuBackend>,
        device_store: Glm53Exl3DeviceStore,
        native_store: Glm53Exl3NativeStore,
        weights: Glm53Exl3TargetWeights,
        vision_catalog: Glm53Exl3VisionCatalog,
        positions: u32,
    ) -> Result<Self> {
        Self::new_multimodal_batched(
            gpu,
            device_store,
            native_store,
            weights,
            vision_catalog,
            positions,
            1,
        )
    }

    /// Construct a batched multimodal GLM-5.3 EXL3 target owning `max_batch`
    /// (`1..=8`) independent sequence slots inside one checked arena.
    pub fn new_multimodal_batched(
        gpu: std::sync::Arc<dyn GpuBackend>,
        device_store: Glm53Exl3DeviceStore,
        native_store: Glm53Exl3NativeStore,
        weights: Glm53Exl3TargetWeights,
        vision_catalog: Glm53Exl3VisionCatalog,
        positions: u32,
        max_batch: u32,
    ) -> Result<Self> {
        Self::new_inner(
            gpu,
            device_store,
            native_store,
            weights,
            Some(vision_catalog),
            positions,
            max_batch,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_inner(
        gpu: std::sync::Arc<dyn GpuBackend>,
        device_store: Glm53Exl3DeviceStore,
        native_store: Glm53Exl3NativeStore,
        weights: Glm53Exl3TargetWeights,
        vision_catalog: Option<Glm53Exl3VisionCatalog>,
        positions: u32,
        max_batch: u32,
        require_exl3_admission: bool,
    ) -> Result<Self> {
        ensure!(
            (1..=8).contains(&max_batch),
            "GLM EXL3 max_batch {max_batch} must be in 1..=8"
        );
        if require_exl3_admission {
            Glm53Model::admit(Glm53AdmissionScope::Exl3TargetOnly)?;
        }
        let negative_control = super::target_only_admission::negative_control_active()?;
        ensure!(
            require_exl3_admission || !negative_control,
            "GLM-5.3 FQ4 target refuses construction while ATLAS_GLM53_NEGATIVE_CONTROL is set"
        );
        ensure!(
            !(negative_control && super::kda_attention::kda_oop_enabled()),
            "ATLAS_GLM53_NEGATIVE_CONTROL=skip-kda-commit cannot be combined with ATLAS_GLM53_KDA_OOP=1"
        );
        let has_custom_routed = weights.layers.iter().any(|l| {
            matches!(
                &l.ffn,
                Glm53Exl3FfnWeights::Moe(moe) if moe.custom_routed.is_some()
            )
        });
        let has_non_graph_custom_routed = weights.layers.iter().any(|l| {
            matches!(
                &l.ffn,
                Glm53Exl3FfnWeights::Moe(moe)
                    if moe.custom_routed.as_ref().is_some_and(|c| !c.supports_ffn_graphs())
            )
        });
        let cublaslt_prewarm = super::cublaslt_prewarm::Setting::from_env()?;
        let ffn_graphs = if has_non_graph_custom_routed {
            super::ffn_graph_runtime::FfnGraphs::disabled()
        } else {
            super::ffn_graph_runtime::FfnGraphs::from_env()?
        };
        let route_policy = Glm53Exl3RoutePolicy::parse(
            std::env::var_os("ATLAS_GLM53_EXL3_ROUTE_PRIVATE").as_deref(),
            std::env::var_os("ATLAS_GLM53_EXL3_ROUTE_PRIVATE_PREFILL").as_deref(),
        )?;
        route_policy.validate_moe_mode(std::env::var_os("ATLAS_GLM53_EXL3_MOE").as_deref())?;
        let dflash2_device_argmax = dflash2_device_argmax_enabled()?;
        let phase_timing =
            TimingSetting::parse(std::env::var_os("ATLAS_GLM53_PHASE_TIMING").as_deref())?;
        let partial_replay = PartialReplaySetting::parse(
            std::env::var_os("ATLAS_GLM53_PARTIAL_WIDE_REPLAY").as_deref(),
        )?;
        ensure!(
            weights.embedding.dtype() == Glm53Exl3NativeDtype::Bf16
                && weights.embedding.shape() == [VOCAB as u64, HIDDEN as u64],
            "GLM EXL3 embedding dtype/shape drift"
        );
        ensure!(
            weights.output_norm.dtype() == Glm53Exl3NativeDtype::F32
                && weights.output_norm.shape() == [HIDDEN as u64],
            "GLM EXL3 output norm dtype/shape drift"
        );
        let (moe_tables_allocation, moe_tables) = build_moe_pointer_tables(gpu.as_ref(), &weights)?;
        for (index, layer) in weights.layers.iter().enumerate() {
            ensure!(
                (index % 4 == 3)
                    == matches!(
                        layer.attention,
                        crate::weight_loader::Glm53Exl3AttentionWeights::Dsa(_)
                    ),
                "GLM EXL3 layer {index} attention topology drift"
            );
            ensure!(
                (index < 3) == matches!(layer.ffn, Glm53Exl3FfnWeights::Dense(_)),
                "GLM EXL3 layer {index} FFN topology drift"
            );
            let layer_has_custom_routed = match &layer.ffn {
                Glm53Exl3FfnWeights::Moe(moe) => moe.custom_routed.is_some(),
                Glm53Exl3FfnWeights::Dense(_) => false,
            };
            if !layer_has_custom_routed {
                ensure!(
                    (index >= 3) == moe_tables[index].is_some(),
                    "GLM EXL3 layer {index} MoE pointer-table topology drift"
                );
            }
        }
        let plan = Glm53ArenaPlan::for_context_batch_env(max_batch, positions, true)?;
        let arena = gpu
            .alloc(usize::try_from(plan.known_bytes)?)
            .context("GLM EXL3 arena allocation")?;
        gpu.memset(arena, 0, usize::try_from(plan.known_bytes)?)?;
        let configured_rows = super::prefill_exl3::configured_layer_major_rows()?;
        let wide_extent = if has_custom_routed {
            let layer_major =
                std::env::var("ATLAS_GLM53_LAYER_MAJOR_PREFILL").as_deref() == Ok("1");
            let custom_rows = if layer_major {
                configured_rows.min(2048)
            } else {
                16
            };
            Glm53WideExtent::for_bounded_context(custom_rows, positions)?
        } else {
            Glm53WideExtent::for_rows(configured_rows, positions)?
        };
        let wide_rows = usize::try_from(wide_extent.rows())?;
        let scratch_extent =
            Glm53WalkScratch::required_bytes_with_extent(route_policy, wide_extent);
        let scratch_bytes = usize::try_from(scratch_extent)?
            .checked_add(256)
            .context("GLM EXL3 aligned scratch allocation overflow")?;
        let scratch_allocation = gpu.alloc(scratch_bytes)?;
        gpu.memset(scratch_allocation, 0, scratch_bytes)?;
        let scratch_base = DevicePtr(
            scratch_allocation
                .0
                .checked_add(255)
                .context("GLM EXL3 scratch alignment overflow")?
                & !255,
        );
        let scratch = Glm53WalkScratch::bind_with_extent(
            scratch_base,
            scratch_extent,
            route_policy,
            wide_extent,
        )?;
        cublaslt_prewarm.initialize(
            gpu.as_ref(),
            scratch_base,
            usize::try_from(scratch_extent)?,
        )?;
        let captures = Glm53CaptureSlots::bind(
            DevicePtr(arena.0 + plan.dflash_captures.offset_bytes),
            plan.dflash_captures.allocation_bytes,
        )?;
        let hyper = weights
            .layers
            .iter()
            .enumerate()
            .map(|(index, layer)| {
                Glm53LayerHyperOperands::resolve_exl3(index, &layer.hyper, &layer.norms)
            })
            .collect::<Result<Vec<_>>>()?;
        let wide_schedule =
            Glm53TargetSchedule::new(Glm53TargetGeometry::exact(u32::try_from(wide_rows)?))?;
        let wide_workspace_bytes = usize::try_from(wide_schedule.workspace.arena_bytes)? + 256;
        let wide_workspace_allocation = gpu.alloc(wide_workspace_bytes)?;
        gpu.memset(wide_workspace_allocation, 0, wide_workspace_bytes)?;
        let last_row_head = std::env::var("ATLAS_GLM53_EXL3_LAST_ROW_HEAD").as_deref() != Ok("0");
        let logits_rows = if last_row_head {
            DFLASH2_MAX_ROWS.max(max_batch as usize)
        } else {
            wide_rows
        };
        let logits = gpu.alloc(logits_rows * VOCAB as usize * 2)?;
        let dflash2_argmax_allocation = gpu.alloc(DFLASH2_ARGMAX_BYTES)?;
        gpu.memset(dflash2_argmax_allocation, 0, DFLASH2_ARGMAX_BYTES)?;
        let dflash2_argmax_kernel = gpu.kernel("glm53_kda", "atlas_glm53_argmax_bf16_rows")?;
        let slot_states = (0..max_batch as usize)
            .map(|slot| bind_slot_state(&plan, arena, slot))
            .collect::<Result<Vec<_>>>()?;
        let kda_states = slot_states[0].kda_states.clone();
        let kda_conv = slot_states[0].kda_conv.clone();
        let dsa_cache = slot_states[0].dsa_cache.clone();
        let staged_loaded = std::env::var_os("ATLAS_GLM53_EXL3_MOE_STAGED").as_deref()
            != Some(std::ffi::OsStr::new("0"));
        let exl3_prefill_overlap =
            Glm53MoeOverlap::from_env(gpu.as_ref(), route_policy.prefill_enabled(), staged_loaded)?;
        let cached_kernels = Glm53Exl3DispatcherKernels::load(
            gpu.as_ref(),
            route_policy,
            exl3_prefill_overlap.as_ref(),
        )?;
        let (prefix_commit_allocation, prefix_commit, prefix_kda_kernels) =
            if super::prefix_commit::prefix_commit_enabled() {
                use super::prefix_commit::PrefixCommitBuffers;
                let kda_rows = super::prefix_commit::kda_snapshot_rows_from(
                    std::env::var("ATLAS_GLM53_PREFIX_COMMIT_ROWS")
                        .ok()
                        .as_deref(),
                )?;
                let bytes = PrefixCommitBuffers::bytes(kda_rows) + 256;
                let allocation = gpu
                    .alloc(bytes)
                    .context("GLM prefix-commit snapshot allocation")?;
                gpu.memset(allocation, 0, bytes)?;
                let base = DevicePtr((allocation.0 + 255) & !255);
                tracing::info!(
                    "GLM prefix commit armed: {} MiB of per-row KDA/DSA snapshots",
                    bytes / (1024 * 1024)
                );
                (
                    allocation,
                    Some(PrefixCommitBuffers::bind(base, kda_rows)?),
                    Some(super::kda_attention::Glm53KdaAttentionKernels::load(
                        gpu.as_ref(),
                    )?),
                )
            } else {
                (DevicePtr::NULL, None, None)
            };
        let initial_slots = (0..max_batch as usize)
            .map(|_| SlotState {
                live: false,
                position: 0,
                nonce: 1,
                generation: 1,
                poisoned_stream: None,
            })
            .collect();
        Ok(Self {
            gpu,
            weights,
            native_store,
            device_store,
            arena,
            wide_workspace_allocation,
            wide_workspace_bytes,
            scratch_allocation,
            scratch_bytes,
            moe_tables_allocation,
            moe_tables,
            scratch,
            captures,
            hyper,
            kda_states,
            kda_conv,
            dsa_cache,
            dsa_verify_backup: Mutex::new(DevicePtr::NULL),
            schedule: Glm53TargetSchedule::new(Glm53TargetGeometry::exact(1))?,
            logits,
            logits_rows,
            cached_kernels,
            dflash2_argmax_allocation,
            dflash2_argmax_kernel,
            dflash2_device_argmax,
            phase_timing,
            partial_replay,
            ffn_graphs,
            exl3_prefill_overlap,
            capacity: positions,
            max_batch,
            plan,
            state: Mutex::new(WalkState {
                position: 0,
                nonce: 1,
                generation: 1,
                poisoned_stream: None,
            }),
            live_sequence: AtomicBool::new(false),
            slot_states,
            slots: Mutex::new(initial_slots),
            verify_binding_owner: VerifyBindingOwner::new(),
            verify_readback: Mutex::new(OwnedReadback::new(logits_rows * VOCAB as usize * 2)?),
            vision_catalog,
            prepared_vision: Mutex::new(PreparedOwner::new()),
            prefill_capture_bank: Mutex::new(CaptureBankOwner::new()),
            dflash2: Mutex::new(None),
            negative_control,
            prefix_commit,
            prefix_commit_allocation,
            prefix_kda_kernels,
        })
    }

    /// Gate diagnostic (`ATLAS_GLM53_STATE_HASH=<file>`, off by default): after
    /// a commit, append a hash of the committed KDA conv shift register and
    /// recurrent state of the first, a middle and the last KDA layer, keyed by
    /// the new position. A speculative arm and a one-row walk arm must agree at
    /// every position both reached; a wrong prefix re-stage cannot hide behind
    /// an output that happens to match. Synchronous D2H: never time with it on.
    pub(super) fn state_hash_probe(&self, position: u32, source: &str, stream: u64) -> Result<()> {
        use std::hash::Hasher;
        use std::io::Write;
        let Some(path) = std::env::var_os("ATLAS_GLM53_STATE_HASH") else {
            return Ok(());
        };
        self.gpu.synchronize(stream)?;
        // `req` is the sequence generation (one per claimed request), so a reader can bind each
        // trace to the request that produced it instead of guessing boundaries from positions.
        let request = self.state.lock().unwrap().generation;
        let mut line = format!("req={request} pos={position} src={source}");
        for ordinal in [0usize, 17, 33] {
            let state = self
                .kda_states
                .iter()
                .find(|state| state.ordinal() == ordinal)
                .context("GLM state hash: KDA ordinal missing")?;
            for (name, buffer) in [
                ("conv", self.kda_conv[ordinal].persistent_state_f32),
                ("rec", state.persistent()),
            ] {
                let mut host = vec![0u8; buffer.bytes];
                self.gpu.copy_d2h(buffer.ptr, &mut host)?;
                let mut hasher = std::collections::hash_map::DefaultHasher::new();
                hasher.write(&host);
                line.push_str(&format!(" o{ordinal}.{name}={:016x}", hasher.finish()));
            }
        }
        // DSA: every layer's committed latent rows and complete pools up to
        // `position`, and the prior tail carry. Rows past `position` are not
        // part of the committed state and are excluded.
        let latent_bytes = usize::try_from(position)? * 1024;
        let pools = usize::try_from(position / 4)?;
        for (ordinal, cache) in self.dsa_cache.iter().enumerate() {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            for (buffer, bytes) in [
                (cache.latent_cache_bf16, latent_bytes),
                (cache.pool_keys_bf16, pools * 256),
                (cache.pool_validity_u8, pools),
                (cache.prior_tail_keys_bf16, cache.prior_tail_keys_bf16.bytes),
                (
                    cache.prior_tail_gates_bf16,
                    cache.prior_tail_gates_bf16.bytes,
                ),
                (
                    cache.prior_tail_validity_u8,
                    cache.prior_tail_validity_u8.bytes,
                ),
            ] {
                ensure!(bytes <= buffer.bytes, "GLM state hash: DSA extent");
                let mut host = vec![0u8; bytes];
                if bytes > 0 {
                    self.gpu.copy_d2h(buffer.ptr, &mut host)?;
                }
                hasher.write(&host);
            }
            line.push_str(&format!(" d{ordinal}={:016x}", hasher.finish()));
            // The validity byte of the first pool past the committed ones,
            // reported separately: a rejected draft row that completed a pool
            // must not leave its validity behind.
            if pools < cache.pool_validity_u8.bytes {
                let mut ahead = [0u8; 1];
                self.gpu
                    .copy_d2h(cache.pool_validity_u8.ptr.offset(pools), &mut ahead)?;
                line.push_str(&format!(" d{ordinal}ahead={}", ahead[0]));
            }
        }
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .context("GLM state hash file")?;
        writeln!(file, "{line}").context("GLM state hash write")?;
        Ok(())
    }

    pub(super) fn prefix_commit_active(&self) -> bool {
        self.prefix_commit.is_some() && self.prefix_kda_kernels.is_some()
    }

    pub(super) fn all_custom_routed_support_ffn_graphs(&self) -> bool {
        self.weights.layers.iter().all(|l| match &l.ffn {
            Glm53Exl3FfnWeights::Moe(moe) => moe
                .custom_routed
                .as_ref()
                .is_none_or(|c| c.supports_ffn_graphs()),
            Glm53Exl3FfnWeights::Dense(_) => true,
        })
    }

    /// Commit rows `0..rows` of the `total_rows`-row exact verify staged at
    /// `start` from the per-row snapshots: KDA recurrent state from snapshot
    /// `rows-1`, the conv shift register by a re-stage of the accepted rows,
    /// the DSA carry from snapshot `rows-1` (after the caller restored the
    /// pre-verify DSA state). Then observe the accepted capture rows.
    pub(super) fn commit_prefix_rows(
        &self,
        start: usize,
        total_rows: usize,
        rows: usize,
        exact_verify: bool,
        stream: u64,
    ) -> Result<()> {
        self.ensure_verify_healthy()?;
        let prefix = self
            .prefix_commit
            .context("GLM prefix commit is not armed")?;
        let kernels = self
            .prefix_kda_kernels
            .as_ref()
            .context("GLM prefix commit KDA kernels missing")?;
        ensure!(
            (2..=8).contains(&total_rows) && (1..total_rows).contains(&rows),
            "GLM prefix commit needs a proper prefix of 2..=8 staged rows"
        );
        let start_u32 = u32::try_from(start)?;
        let rows_u32 = u32::try_from(rows)?;
        let total_u32 = u32::try_from(total_rows)?;
        ensure!(
            self.position() == start_u32,
            "GLM prefix commit position drift"
        );
        let nonce = {
            let mut state = self.state.lock().unwrap();
            state.nonce = state.nonce.wrapping_add(1).max(1);
            state.nonce
        };
        let gpu = self.gpu.as_ref();
        // Gate control only: commit the KDA state one row PAST the accepted
        // prefix (an accept-path off-by-one). Must fail the output and state gates.
        let extra_row = std::env::var("ATLAS_GLM53_SPEC_CONTROL_COMMIT_EXTRA_ROW").as_deref()
            == Ok("1")
            && rows + 1 < total_rows;
        let kda_row = if extra_row { rows } else { rows - 1 };
        for state in &self.kda_states {
            let snapshot = prefix.kda_row(state.ordinal(), kda_row)?;
            kernels.restore_kda_snapshot_bf16(gpu, snapshot, state.persistent(), stream)?;
        }
        let buffers = self.scratch.kda_buffers_rows(total_u32)?;
        let legacy_restage =
            std::env::var("ATLAS_GLM53_PREFIX_COMMIT_CONTROL_LEGACY_RESTAGE").as_deref() == Ok("1");
        for (index, layer) in self.weights.layers.iter().enumerate() {
            let crate::weight_loader::Glm53Exl3AttentionWeights::Kda(weights) = &layer.attention
            else {
                continue;
            };
            let ordinal = super::dispatch::kda_ordinal(index)
                .context("GLM prefix commit KDA ordinal drift")?;
            kernels.restage_conv_prefix(
                gpu,
                weights,
                buffers,
                if legacy_restage {
                    // Gate control only: the pre-fix inputs (the shared verify
                    // scratch, i.e. the LAST KDA layer's projections). Must fail
                    // the state gate.
                    let head = |b: GgmlIqBuffer| GgmlIqBuffer {
                        ptr: b.ptr,
                        bytes: rows * 16_384,
                    };
                    [
                        head(buffers.q_proj_bf16),
                        head(buffers.k_proj_bf16),
                        head(buffers.v_proj_bf16),
                    ]
                } else {
                    [
                        prefix.conv_input(ordinal, 0, rows)?,
                        prefix.conv_input(ordinal, 1, rows)?,
                        prefix.conv_input(ordinal, 2, rows)?,
                    ]
                },
                total_u32,
                rows_u32,
                self.kda_conv[ordinal],
                start_u32,
                self.capacity,
                nonce,
                stream,
            )?;
        }
        for (ordinal, cache) in self.dsa_cache.iter().enumerate() {
            super::prefix_commit::dsa_snapshot_copy(
                gpu,
                cache,
                super::prefix_commit::dsa_row_slot(prefix.dsa_layer(ordinal)?, rows - 1)?,
                start_u32,
                rows_u32,
                self.capacity,
                false,
                stream,
            )?;
        }
        self.gpu.synchronize(stream)?;
        self.state.lock().unwrap().position = start_u32 + rows_u32;
        self.state_hash_probe(start_u32 + rows_u32, "prefix", stream)?;
        let mut dflash2 = self.dflash2.lock().unwrap();
        let runtime = dflash2
            .as_mut()
            .context("GLM DFlash2 runtime disappeared during prefix commit")?;
        if exact_verify {
            runtime.observe_target_rows_ordered(self, rows_u32, stream)
        } else {
            runtime.observe_target_rows(self, rows_u32, stream)
        }
    }

    pub fn install_dflash2(&self, root: &Path) -> Result<()> {
        // admit() validates the compiled speculative evidence (flux-only, source-
        // pinned) and is the single gate: with the evidence pending it refuses
        // unless the operator set the bring-up escape, which P2/P3 measurement
        // runs need. A second unconditional validate() here would make the
        // escape unusable and the evidence impossible to measure.
        let evidence = super::speculative_admission::GLM53_SPECULATIVE_EVIDENCE.validate();
        tracing::info!(
            "GLM53_SPEC_SOURCES fnv1a64={} evidence={}",
            super::speculative_admission::compiled_spec_source_fnv1a64(),
            if evidence.is_ok() {
                "valid"
            } else {
                "not-admitting"
            }
        );
        Glm53Model::admit(Glm53AdmissionScope::Speculative)?;
        let mut guard = self.dflash2.lock().unwrap();
        ensure!(guard.is_none(), "GLM DFlash2 runtime is already installed");
        *guard = Some(Glm53Dflash2Runtime::load(
            self.gpu.as_ref(),
            root,
            &self.weights.lm_head,
        )?);
        Ok(())
    }

    pub(super) fn has_dflash2(&self) -> bool {
        self.dflash2.lock().unwrap().is_some()
    }

    pub(in crate::model::glm53) fn ensure_dflash2_proposal_ready(&self) -> Result<()> {
        self.ensure_verify_healthy()
    }

    pub(super) fn propose_dflash2(
        &self,
        anchor: u32,
        requested: usize,
        stream: u64,
    ) -> Result<Vec<u32>> {
        self.ensure_verify_healthy()?;
        ensure!(
            (1..=7).contains(&requested),
            "GLM DFlash2 supports 1..=7 drafts"
        );
        let identity = self.phase_timing.enabled().then(|| {
            let state = self.state.lock().unwrap();
            (state.generation, state.position)
        });
        let guard = self.dflash2.lock().unwrap();
        let runtime = guard
            .as_ref()
            .context("GLM DFlash2 runtime is not installed")?;
        let clock = HostClock::default();
        let timing = PhaseRecorder::new(self.phase_timing, &clock);
        let result = timing.measure(Phase::Proposal, || {
            Ok(runtime.propose(self, anchor, stream)?[..requested].to_vec())
        });
        if let Some((generation, start)) = identity {
            timing.emit(TimingContext {
                kind: "proposal",
                generation,
                start: start as usize,
                rows: DFLASH2_MAX_ROWS,
                stream,
                outcome: if result.is_ok() { "proposed" } else { "error" },
                accepted: None,
                readback_bytes: 0,
            });
        }
        result
    }

    pub(super) fn claim_sequence(&self) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        let generation = state
            .generation
            .checked_add(1)
            .context("GLM request generation exhausted")?;
        ensure!(
            self.live_sequence
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok(),
            "GLM EXL3 serves one sequence; a second concurrent request was refused"
        );
        state.generation = generation;
        Ok(())
    }

    pub(super) fn release_sequence(&self) {
        self.live_sequence.store(false, Ordering::Release);
    }

    pub(super) fn claim_sequence_slot(&self) -> Result<usize> {
        // Prefer slot 0 first so single-sequence paths (DFlash2, state probe) stay on slot 0.
        if self
            .live_sequence
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            let mut state = self.state.lock().unwrap();
            let generation = state
                .generation
                .checked_add(1)
                .context("GLM request generation exhausted")?;
            state.generation = generation;
            return Ok(0);
        }
        let mut slots = self.slots.lock().unwrap();
        for (slot_idx, slot) in slots.iter_mut().enumerate().skip(1) {
            if !slot.live {
                let generation = slot
                    .generation
                    .checked_add(1)
                    .context("GLM slot generation exhausted")?;
                slot.generation = generation;
                slot.live = true;
                return Ok(slot_idx);
            }
        }
        bail!(
            "GLM EXL3 all {} sequence slots are live; concurrent request refused",
            self.max_batch
        )
    }

    pub(super) fn release_sequence_slot(&self, slot: usize) {
        if slot == 0 {
            self.live_sequence.store(false, Ordering::Release);
        } else if let Some(entry) = self.slots.lock().unwrap().get_mut(slot) {
            entry.live = false;
        }
    }

    pub(super) fn slot_position(&self, slot: usize) -> Result<u32> {
        ensure!(
            slot < self.max_batch as usize,
            "GLM EXL3 slot {slot} outside 0..{}",
            self.max_batch
        );
        if slot == 0 {
            Ok(self.state.lock().unwrap().position)
        } else {
            Ok(self.slots.lock().unwrap()[slot].position)
        }
    }

    pub(super) fn set_slot_position(&self, slot: usize, pos: u32) -> Result<()> {
        ensure!(
            slot < self.max_batch as usize,
            "GLM EXL3 slot {slot} outside 0..{}",
            self.max_batch
        );
        if slot == 0 {
            self.state.lock().unwrap().position = pos;
        } else {
            self.slots.lock().unwrap()[slot].position = pos;
        }
        Ok(())
    }

    pub(super) fn slot_poisoned_stream(&self, slot: usize) -> Result<Option<u64>> {
        ensure!(
            slot < self.max_batch as usize,
            "GLM EXL3 slot {slot} outside 0..{}",
            self.max_batch
        );
        if slot == 0 {
            Ok(self.state.lock().unwrap().poisoned_stream)
        } else {
            Ok(self.slots.lock().unwrap()[slot].poisoned_stream)
        }
    }

    pub(super) fn bump_slot_generation_and_poison(
        &self,
        slot: usize,
        poison: Option<u64>,
    ) -> Result<()> {
        ensure!(
            slot < self.max_batch as usize,
            "GLM EXL3 slot {slot} outside 0..{}",
            self.max_batch
        );
        if slot == 0 {
            let mut state = self.state.lock().unwrap();
            state.generation = state
                .generation
                .checked_add(1)
                .context("GLM request generation exhausted before reset")?;
            state.poisoned_stream = poison;
        } else {
            let mut slots = self.slots.lock().unwrap();
            let entry = &mut slots[slot];
            entry.generation = entry
                .generation
                .checked_add(1)
                .context("GLM slot generation exhausted before reset")?;
            entry.poisoned_stream = poison;
        }
        Ok(())
    }

    pub(super) fn finish_slot_reset(&self, slot: usize) -> Result<()> {
        ensure!(
            slot < self.max_batch as usize,
            "GLM EXL3 slot {slot} outside 0..{}",
            self.max_batch
        );
        if slot == 0 {
            let mut state = self.state.lock().unwrap();
            state.position = 0;
            state.poisoned_stream = None;
        } else {
            let mut slots = self.slots.lock().unwrap();
            let entry = &mut slots[slot];
            entry.position = 0;
            entry.poisoned_stream = None;
        }
        Ok(())
    }

    fn next_slot_pos_and_nonce(&self, slot: usize, add_rows: u32) -> Result<(u32, u64)> {
        ensure!(
            slot < self.max_batch as usize,
            "GLM EXL3 slot {slot} outside 0..{}",
            self.max_batch
        );
        if slot == 0 {
            let mut state = self.state.lock().unwrap();
            ensure!(
                state.poisoned_stream.is_none(),
                "GLM sequence slot 0 is poisoned; successful reset required"
            );
            let position = state.position;
            ensure!(
                position
                    .checked_add(add_rows)
                    .is_some_and(|end| end <= self.capacity),
                "GLM EXL3 sequence slot 0 reached capacity"
            );
            state.nonce = state.nonce.wrapping_add(1).max(1);
            Ok((position, state.nonce))
        } else {
            let mut slots = self.slots.lock().unwrap();
            let entry = &mut slots[slot];
            ensure!(
                entry.poisoned_stream.is_none(),
                "GLM sequence slot {slot} is poisoned; successful reset required"
            );
            let position = entry.position;
            ensure!(
                position
                    .checked_add(add_rows)
                    .is_some_and(|end| end <= self.capacity),
                "GLM EXL3 sequence slot {slot} reached capacity"
            );
            entry.nonce = entry.nonce.wrapping_add(1).max(1);
            Ok((position, entry.nonce))
        }
    }

    pub(super) fn vocab(&self) -> usize {
        VOCAB as usize
    }

    pub(super) fn logits_ptr(&self) -> DevicePtr {
        self.logits
    }

    pub(super) fn bind_thread(&self) -> Result<()> {
        self.gpu.bind_to_thread()
    }

    pub(super) fn copy_logits(&self, logits: DevicePtr, destination: &mut [u8]) -> Result<()> {
        // This also supports scalar BF16 probes and every requested verify row.
        self.copy_policy_logits(
            logits,
            destination.len(),
            destination,
            self.gpu.default_stream(),
        )
    }

    fn workspace(&self) -> Result<Glm53BoundWorkspace> {
        Glm53BoundWorkspace::bind(
            &self.plan.workspace,
            DevicePtr(self.arena.0 + self.plan.transient.offset_bytes),
            self.plan.workspace.arena_bytes,
        )
    }

    fn embed(&self, token: u32, destination: GgmlIqBuffer, stream: u64) -> Result<()> {
        ensure!(
            token < VOCAB,
            "GLM EXL3 token {token} is outside vocabulary"
        );
        let row_bytes = HIDDEN as usize * 2;
        ensure!(
            destination.bytes == row_bytes,
            "GLM EXL3 embedding destination drift"
        );
        let offset = u64::from(token) * row_bytes as u64;
        self.gpu.copy_d2d_async(
            DevicePtr(self.weights.embedding.ptr().0 + offset),
            destination.ptr,
            row_bytes,
            stream,
        )
    }

    fn commit_accepted(&self, stream: u64) -> Result<()> {
        self.commit_accepted_slot(0, stream)
    }

    fn commit_accepted_slot(&self, slot: usize, stream: u64) -> Result<()> {
        if self.negative_control {
            // Admission gate negative control: the KDA carry never advances.
            // Refused by admission; reachable only on the bring-up escape.
            return Ok(());
        }
        for state in &self.slot_states[slot].kda_states {
            let staged = state.buffer();
            self.gpu
                .copy_d2d_async(staged.ptr, state.persistent().ptr, staged.bytes, stream)?;
        }
        self.commit_conv_only_slot(slot, stream)
    }

    /// Conv shift-register commit alone (`ATLAS_GLM53_KDA_OOP=1` one-row walk,
    /// whose recurrence already updated persistent state in place).
    fn commit_conv_only(&self, stream: u64) -> Result<()> {
        self.commit_conv_only_slot(0, stream)
    }

    fn commit_conv_only_slot(&self, slot: usize, stream: u64) -> Result<()> {
        if self.negative_control {
            return Ok(());
        }
        for conv in &self.slot_states[slot].kda_conv {
            self.gpu.copy_d2d_async(
                conv.staged_state_f32.ptr,
                conv.persistent_state_f32.ptr,
                conv.staged_state_f32.bytes,
                stream,
            )?;
        }
        Ok(())
    }

    fn walk_input(&self, input: WalkInput, stream: u64) -> Result<DevicePtr> {
        self.ensure_verify_healthy()?;
        let (position, nonce) = {
            let mut state = self.state.lock().unwrap();
            let position = state.position;
            state.nonce = state.nonce.wrapping_add(1).max(1);
            (position, state.nonce)
        };
        ensure!(
            position < self.capacity,
            "GLM EXL3 sequence reached capacity"
        );
        let workspace = self.workspace()?;
        match input {
            WalkInput::Token(token) => self.embed(token, workspace.collapsed, stream)?,
            WalkInput::ExternalEmbedding(source) => {
                ensure!(
                    source != DevicePtr::NULL,
                    "GLM EXL3 external embedding is null"
                );
                self.gpu.copy_d2d_async(
                    source,
                    workspace.collapsed.ptr,
                    HIDDEN as usize * 2,
                    stream,
                )?;
            }
        }
        let dispatcher = Glm53Dispatcher::new_exl3_cached(
            &self.cached_kernels,
            1,
            workspace,
            &self.hyper,
            GgmlIqBuffer {
                ptr: self.weights.output_norm.ptr(),
                bytes: self.weights.output_norm.bytes(),
            },
            self.scratch,
            self.captures,
            &self.weights.layers,
            &self.moe_tables,
            self.exl3_prefill_overlap.as_ref(),
            Glm53AttentionBinding {
                kda_states: self.kda_states.clone(),
                kda_conv: self.kda_conv.clone(),
                dsa_cache: self.dsa_cache.clone(),
                geometry: Glm53DsaLayerGeometry {
                    position,
                    capacity: self.capacity,
                    nonce,
                },
                prefix: None,
            },
            &self.weights.lm_head,
            GgmlIqBuffer {
                ptr: self.logits,
                bytes: VOCAB as usize * 2,
            },
        )?;
        let graph_groups = self.all_custom_routed_support_ffn_graphs()
            && self.ffn_graphs.eligible_scalar(self.gpu.as_ref(), stream)?;
        let mut events = self.schedule.events().iter();
        while let Some(event) = events.next() {
            if graph_groups
                && let crate::layers::Glm53TargetEvent::PostAttention { layer } = event
                && (3..=44).contains(layer)
            {
                use crate::layers::{Glm53TargetEvent, Glm53TargetFfnKind};
                ensure!(
                    events.next()
                        == Some(&Glm53TargetEvent::Ffn {
                            layer: *layer,
                            kind: Glm53TargetFfnKind::Moe
                        })
                        && events.next() == Some(&Glm53TargetEvent::PostFfn { layer: *layer }),
                    "GLM FFN graph schedule group changed"
                );
                super::ffn_graph::with_failure_owner(
                    || {
                        self.ffn_graphs.execute_scalar(
                            &dispatcher,
                            self.gpu.as_ref(),
                            *layer,
                            super::ffn_graph::Binding {
                                stream,
                                owners: [
                                    self.arena.0,
                                    self.scratch_allocation.0,
                                    if self.moe_tables_allocation.0 != 0 {
                                        self.moe_tables_allocation.0
                                    } else {
                                        self.wide_workspace_allocation.0
                                    },
                                ],
                            },
                        )
                    },
                    || self.poison_verify(stream),
                )?;
                continue;
            }
            dispatcher
                .dispatch(self.gpu.as_ref(), event, stream)
                .with_context(|| format!("GLM EXL3 walk failed at {event:?}"))?;
        }
        if super::kda_attention::kda_oop_enabled() {
            // The one-row walk ran its recurrence in place on persistent state;
            // only the conv shift-register still needs the staged -> persistent copy.
            self.commit_conv_only(stream)?;
        } else {
            self.commit_accepted(stream)?;
        }
        self.gpu.synchronize(stream)?;
        target_staged_exl3::dump_last_row_logits(self.gpu.as_ref(), self.logits, 1)?;
        self.state.lock().unwrap().position = position + 1;
        self.state_hash_probe(position + 1, "walk", stream)?;
        if let Some(runtime) = self.dflash2.lock().unwrap().as_mut() {
            runtime.observe_target(self, stream)?;
        }
        Ok(self.logits)
    }

    fn walk_input_for_slot(&self, slot: usize, input: WalkInput, stream: u64) -> Result<DevicePtr> {
        if slot == 0 {
            return self.walk_input(input, stream);
        }
        let (position, nonce) = self.next_slot_pos_and_nonce(slot, 1)?;
        let workspace = self.workspace()?;
        match input {
            WalkInput::Token(token) => self.embed(token, workspace.collapsed, stream)?,
            WalkInput::ExternalEmbedding(source) => {
                ensure!(
                    source != DevicePtr::NULL,
                    "GLM EXL3 external embedding is null"
                );
                self.gpu.copy_d2d_async(
                    source,
                    workspace.collapsed.ptr,
                    HIDDEN as usize * 2,
                    stream,
                )?;
            }
        }
        let slot_bufs = &self.slot_states[slot];
        let dispatcher = Glm53Dispatcher::new_exl3_cached(
            &self.cached_kernels,
            1,
            workspace,
            &self.hyper,
            GgmlIqBuffer {
                ptr: self.weights.output_norm.ptr(),
                bytes: self.weights.output_norm.bytes(),
            },
            self.scratch,
            self.captures,
            &self.weights.layers,
            &self.moe_tables,
            self.exl3_prefill_overlap.as_ref(),
            Glm53AttentionBinding {
                kda_states: slot_bufs.kda_states.clone(),
                kda_conv: slot_bufs.kda_conv.clone(),
                dsa_cache: slot_bufs.dsa_cache.clone(),
                geometry: Glm53DsaLayerGeometry {
                    position,
                    capacity: self.capacity,
                    nonce,
                },
                prefix: None,
            },
            &self.weights.lm_head,
            GgmlIqBuffer {
                ptr: self.logits,
                bytes: VOCAB as usize * 2,
            },
        )?;
        let graph_groups = self.all_custom_routed_support_ffn_graphs()
            && self.ffn_graphs.eligible_scalar(self.gpu.as_ref(), stream)?;
        let mut events = self.schedule.events().iter();
        while let Some(event) = events.next() {
            if graph_groups
                && let crate::layers::Glm53TargetEvent::PostAttention { layer } = event
                && (3..=44).contains(layer)
            {
                use crate::layers::{Glm53TargetEvent, Glm53TargetFfnKind};
                ensure!(
                    events.next()
                        == Some(&Glm53TargetEvent::Ffn {
                            layer: *layer,
                            kind: Glm53TargetFfnKind::Moe
                        })
                        && events.next() == Some(&Glm53TargetEvent::PostFfn { layer: *layer }),
                    "GLM FFN graph schedule group changed"
                );
                super::ffn_graph::with_failure_owner(
                    || {
                        self.ffn_graphs.execute_scalar(
                            &dispatcher,
                            self.gpu.as_ref(),
                            *layer,
                            super::ffn_graph::Binding {
                                stream,
                                owners: [
                                    self.arena.0,
                                    self.scratch_allocation.0,
                                    if self.moe_tables_allocation.0 != 0 {
                                        self.moe_tables_allocation.0
                                    } else {
                                        self.wide_workspace_allocation.0
                                    },
                                ],
                            },
                        )
                    },
                    || {
                        let _ = self.bump_slot_generation_and_poison(slot, Some(stream));
                    },
                )?;
                continue;
            }
            dispatcher
                .dispatch(self.gpu.as_ref(), event, stream)
                .with_context(|| format!("GLM EXL3 slot {slot} walk failed at {event:?}"))?;
        }
        if super::kda_attention::kda_oop_enabled() {
            self.commit_conv_only_slot(slot, stream)?;
        } else {
            self.commit_accepted_slot(slot, stream)?;
        }
        self.gpu.synchronize(stream)?;
        self.set_slot_position(slot, position + 1)?;
        Ok(self.logits)
    }

    pub(super) fn walk(&self, token: u32, stream: u64) -> Result<DevicePtr> {
        self.walk_input(WalkInput::Token(token), stream)
    }

    pub(super) fn observe_committed_wide_rows(&self, rows: u32, stream: u64) -> Result<()> {
        if let Some(runtime) = self.dflash2.lock().unwrap().as_mut() {
            runtime.observe_target_rows(self, rows, stream)?;
        }
        Ok(())
    }

    pub fn decode_token(&self, token: u32, stream: u64) -> Result<DevicePtr> {
        self.walk(token, stream)
    }

    pub fn decode_token_for_slot(&self, slot: usize, token: u32, stream: u64) -> Result<DevicePtr> {
        self.walk_input_for_slot(slot, WalkInput::Token(token), stream)
    }

    /// Decode `B = tokens.len()` (`1..=max_batch`, `max_batch <= 8`) active
    /// sequences in one forward pass.
    ///
    /// - `B == 1` delegates directly to `decode_token_for_slot` (preserving
    ///   100% of scalar FFN graph capture speed).
    /// - `B >= 2` batches all stateless ops (`ExpandMhc`, `PreAttention`,
    ///   `PostAttention`, `Ffn` dense + routed MoE, `PostFfn`, `OrderedMean`,
    ///   `FinalNormF32`, `LmHeadF32`) and attention input/output projections
    ///   across `rows = B`, while running per-slot KDA conv+recurrence and
    ///   per-slot DSA cache/pool/score/topk/selected-attention against each
    ///   slot's independent arena buffers. Writes `[B, VOCAB]` BF16 logits
    ///   starting at `self.logits_ptr()`.
    pub fn decode_batch_slots(
        &self,
        tokens: &[u32],
        seq_slots: &[usize],
        stream: u64,
    ) -> Result<()> {
        let batch = tokens.len();
        ensure!(
            batch > 0
                && batch == seq_slots.len()
                && batch <= self.max_batch as usize
                && batch <= DFLASH2_MAX_ROWS,
            "GLM EXL3 decode_batch_slots expects 1..={} matched tokens and slots, got {}/{}",
            self.max_batch.min(DFLASH2_MAX_ROWS as u32),
            tokens.len(),
            seq_slots.len()
        );
        if batch == 1 {
            self.decode_token_for_slot(seq_slots[0], tokens[0], stream)?;
            return Ok(());
        }
        for (i, &slot) in seq_slots.iter().enumerate() {
            ensure!(
                slot < self.max_batch as usize,
                "GLM EXL3 decode_batch_slots slot {slot} outside 0..{}",
                self.max_batch
            );
            for &other in &seq_slots[i + 1..] {
                ensure!(
                    slot != other,
                    "GLM EXL3 decode_batch_slots received duplicate slot {slot}"
                );
            }
        }
        for &token in tokens {
            ensure!(
                token < VOCAB,
                "GLM EXL3 decode_batch_slots token {token} outside vocabulary"
            );
        }

        let mut positions = Vec::with_capacity(batch);
        let mut nonces = Vec::with_capacity(batch);
        let mut geometries = Vec::with_capacity(batch);
        for &slot in seq_slots {
            let (position, nonce) = self.next_slot_pos_and_nonce(slot, 1)?;
            positions.push(position);
            nonces.push(nonce);
            geometries.push(Glm53DsaLayerGeometry {
                position,
                capacity: self.capacity,
                nonce,
            });
        }

        let rows = u32::try_from(batch)?;
        let schedule = Glm53TargetSchedule::new(Glm53TargetGeometry::exact(rows))?;
        let aligned_addr = self
            .wide_workspace_allocation
            .0
            .checked_add(255)
            .context("GLM wide workspace address overflow")?
            & !255;
        let padding = usize::try_from(aligned_addr - self.wide_workspace_allocation.0)?;
        let available = self
            .wide_workspace_bytes
            .checked_sub(padding)
            .context("GLM wide workspace allocation smaller than alignment padding")?;
        let workspace = Glm53BoundWorkspace::bind(
            &schedule.workspace,
            DevicePtr(aligned_addr),
            u64::try_from(available)?,
        )?;
        self.embed_dflash_tokens(tokens, workspace.collapsed, stream)?;

        let lead = &self.slot_states[seq_slots[0]];
        let dispatcher = Glm53Dispatcher::new_exl3_cached(
            &self.cached_kernels,
            rows,
            workspace,
            &self.hyper,
            GgmlIqBuffer {
                ptr: self.weights.output_norm.ptr(),
                bytes: self.weights.output_norm.bytes(),
            },
            self.scratch,
            self.captures,
            &self.weights.layers,
            &self.moe_tables,
            self.exl3_prefill_overlap.as_ref(),
            Glm53AttentionBinding {
                kda_states: lead.kda_states.clone(),
                kda_conv: lead.kda_conv.clone(),
                dsa_cache: lead.dsa_cache.clone(),
                geometry: geometries[0],
                prefix: None,
            },
            &self.weights.lm_head,
            GgmlIqBuffer {
                ptr: self.logits,
                bytes: batch * VOCAB as usize * 2,
            },
        )?;

        for event in schedule.events() {
            match event {
                crate::layers::Glm53TargetEvent::Attention {
                    layer,
                    kind: crate::layers::Glm53TargetAttentionKind::Kda,
                } => {
                    let ordinal = super::dispatch::kda_ordinal(usize::try_from(*layer)?)
                        .context("GLM batched decode KDA ordinal missing")?;
                    let kda_states: Vec<Glm53KdaScratchState> = seq_slots
                        .iter()
                        .map(|&slot| self.slot_states[slot].kda_states[ordinal])
                        .collect();
                    let kda_convs: Vec<Glm53KdaConvSlots> = seq_slots
                        .iter()
                        .map(|&slot| self.slot_states[slot].kda_conv[ordinal])
                        .collect();
                    dispatcher.dispatch_kda_batched_decode(
                        self.gpu.as_ref(),
                        *layer,
                        &kda_states,
                        &kda_convs,
                        &positions,
                        self.capacity,
                        &nonces,
                        stream,
                    )?;
                }
                crate::layers::Glm53TargetEvent::Attention {
                    layer,
                    kind: crate::layers::Glm53TargetAttentionKind::Dsa,
                } => {
                    let ordinal = super::dispatch::dsa_ordinal(usize::try_from(*layer)?)
                        .context("GLM batched decode DSA ordinal missing")?;
                    let dsa_caches: Vec<Glm53DsaCacheSlots> = seq_slots
                        .iter()
                        .map(|&slot| self.slot_states[slot].dsa_cache[ordinal])
                        .collect();
                    dispatcher.dispatch_dsa_batched_decode(
                        self.gpu.as_ref(),
                        *layer,
                        &dsa_caches,
                        &geometries,
                        stream,
                    )?;
                }
                crate::layers::Glm53TargetEvent::CaptureWidenedMhc { .. } => {
                    // Batched decode (B >= 2) has no DFlash2 capture consumer.
                }
                _ => {
                    dispatcher
                        .dispatch(self.gpu.as_ref(), event, stream)
                        .with_context(|| format!("GLM EXL3 batched decode failed at {event:?}"))?;
                }
            }
        }
        self.gpu.synchronize(stream)?;
        for (&slot, &position) in seq_slots.iter().zip(&positions) {
            self.set_slot_position(slot, position + 1)?;
        }
        Ok(())
    }

    /// Prefill `tokens` into `slot` starting at `chunk_start`.
    ///
    /// Only resets `slot` when `chunk_start == 0`, allowing chunked prefill
    /// (`chunk_start > 0`) to continue cleanly without wiping state.
    pub fn prefill_for_slot(
        &self,
        slot: usize,
        tokens: &[u32],
        chunk_start: usize,
        stream: u64,
    ) -> Result<DevicePtr> {
        ensure!(
            slot < self.max_batch as usize,
            "GLM EXL3 prefill slot {slot} outside 0..{}",
            self.max_batch
        );
        ensure!(!tokens.is_empty(), "GLM EXL3 prefill needs a token");
        let has_vision = self.prepared_vision.lock().unwrap().has_owner();
        if slot == 0 && chunk_start == 0 && (self.max_batch == 1 || has_vision) {
            return self.prefill_request(tokens, stream);
        }
        if chunk_start == 0 {
            self.reset_slot(slot)?;
        }
        let expected_start = u32::try_from(chunk_start)?;
        let current_pos = self.slot_position(slot)?;
        ensure!(
            current_pos == expected_start,
            "GLM EXL3 slot {slot} prefill chunk_start={chunk_start} disagrees with position={current_pos}"
        );
        let chunk_rows = u32::try_from(tokens.len())?;
        ensure!(
            expected_start
                .checked_add(chunk_rows)
                .is_some_and(|end| end <= self.capacity),
            "GLM EXL3 slot {slot} prefill exceeds sequence capacity {}",
            self.capacity
        );
        if let Some(config) = super::prefill_exl3::requested_wide_prefill(false)? {
            self.prefill_tokens_wide_for_slot(slot, tokens, config, stream)
        } else {
            let mut logits = self.logits;
            for &token in tokens {
                logits = self.decode_token_for_slot(slot, token, stream)?;
            }
            Ok(logits)
        }
    }

    pub(super) fn verify_tokens_full_for_slot(
        &self,
        slot: usize,
        tokens: &[u32],
        stream: u64,
    ) -> Result<DevicePtr> {
        let allocated_max =
            usize::try_from(self.scratch.max_wide_rows())?.min(GLM53_EXL3_MAX_WIDE_ROWS);
        let max_rows = if glm53_layer_major_prefill_active() {
            allocated_max
        } else {
            8.min(allocated_max)
        };
        ensure!(
            (2..=max_rows).contains(&tokens.len()),
            "GLM EXL3 slot {slot} wide chunk needs 2..={max_rows} rows"
        );
        let rows = u32::try_from(tokens.len())?;
        let (position, nonce) = self.next_slot_pos_and_nonce(slot, rows)?;
        let schedule = Glm53TargetSchedule::new(Glm53TargetGeometry::exact(rows))?;
        let aligned_addr = self
            .wide_workspace_allocation
            .0
            .checked_add(255)
            .context("GLM wide workspace address overflow")?
            & !255;
        let padding = usize::try_from(aligned_addr - self.wide_workspace_allocation.0)?;
        let available = self
            .wide_workspace_bytes
            .checked_sub(padding)
            .context("GLM wide workspace allocation smaller than alignment padding")?;
        let workspace = Glm53BoundWorkspace::bind(
            &schedule.workspace,
            DevicePtr(aligned_addr),
            u64::try_from(available)?,
        )?;
        self.embed_dflash_tokens(tokens, workspace.collapsed, stream)?;
        let slot_bufs = &self.slot_states[slot];
        let dispatcher = Glm53Dispatcher::new_exl3_cached(
            &self.cached_kernels,
            rows,
            workspace,
            &self.hyper,
            GgmlIqBuffer {
                ptr: self.weights.output_norm.ptr(),
                bytes: self.weights.output_norm.bytes(),
            },
            self.scratch,
            self.captures,
            &self.weights.layers,
            &self.moe_tables,
            self.exl3_prefill_overlap.as_ref(),
            Glm53AttentionBinding {
                kda_states: slot_bufs.kda_states.clone(),
                kda_conv: slot_bufs.kda_conv.clone(),
                dsa_cache: slot_bufs.dsa_cache.clone(),
                geometry: Glm53DsaLayerGeometry {
                    position,
                    capacity: self.capacity,
                    nonce,
                },
                prefix: None,
            },
            &self.weights.lm_head,
            GgmlIqBuffer {
                ptr: self.logits,
                bytes: self.logits_rows * VOCAB as usize * 2,
            },
        )?;
        for event in schedule.events() {
            dispatcher
                .dispatch(self.gpu.as_ref(), event, stream)
                .with_context(|| format!("GLM EXL3 slot {slot} wide chunk failed at {event:?}"))?;
        }
        self.commit_accepted_slot(slot, stream)?;
        self.gpu.synchronize(stream)?;
        self.set_slot_position(slot, position + rows)?;
        Ok(self.logits)
    }

    /// Consume caller-owned `[rows,4096]` BF16 embeddings through the same
    /// sequential target state transition used by token embeddings. This is
    /// the exact language-side splice seam for GLM vision rows.
    pub fn prefill_embeddings(
        &self,
        embeddings: Glm53Exl3Buffer,
        stream: u64,
    ) -> Result<DevicePtr> {
        let row_bytes = HIDDEN as usize * 2;
        let rows = external_embedding_rows(embeddings)?;
        ensure!(
            self.position()
                .checked_add(u32::try_from(rows)?)
                .is_some_and(|end| end <= self.capacity),
            "GLM EXL3 external embeddings exceed sequence capacity"
        );
        let mut logits = self.logits;
        for row in 0..rows {
            logits = self.walk_input(
                WalkInput::ExternalEmbedding(embeddings.ptr.offset(row * row_bytes)),
                stream,
            )?;
        }
        Ok(logits)
    }

    fn verify_tokens_staged(&self, tokens: &[u32], stream: u64) -> Result<(DevicePtr, u32, u32)> {
        self.verify_inputs_staged(tokens.len(), stream, |destination, _position| {
            self.embed_dflash_tokens(tokens, destination, stream)
        })
    }

    /// Execute one layer-major causal verifier chunk and commit its full state.
    pub fn verify_tokens_full(&self, tokens: &[u32], stream: u64) -> Result<DevicePtr> {
        let (logits, position, rows) = self.verify_tokens_staged(tokens, stream)?;
        self.commit_accepted(stream)?;
        self.gpu.synchronize(stream)?;
        self.state.lock().unwrap().position = position + rows;
        Ok(logits)
    }

    /// `verify_tokens_full` inside the exact-verification scope, the arithmetic
    /// the DFlash2 transaction runs under `ATLAS_GLM53_EXACT_VERIFY=1`. A cost
    /// probe for the verify body only: no DSA snapshot, no drafter, no policy.
    pub fn verify_tokens_full_exact(&self, tokens: &[u32], stream: u64) -> Result<DevicePtr> {
        crate::layers::ops::with_glm53_exact_verify(|| self.verify_tokens_full(tokens, stream))
    }

    /// Capture one fixed-position K8 verifier body, then time exactly one graph
    /// replay. This is deliberately a qualification probe rather than a graph
    /// cache: kernel scalar arguments still contain `position` and `nonce`, so
    /// reusing the executable at another position would be incorrect.
    pub fn verify_tokens_full_graph_probe(
        &self,
        tokens: &[u32],
        stream: u64,
    ) -> Result<(DevicePtr, f64)> {
        self.ensure_verify_healthy()?;
        ensure!(
            stream != 0,
            "GLM EXL3 graph probe needs a non-legacy stream"
        );
        ensure!(
            !target_staged_exl3::wide_timing_enabled()?,
            "GLM EXL3 event timing cannot synchronize during graph capture"
        );
        ensure!(
            (2..=8).contains(&tokens.len()),
            "GLM EXL3 graph verifier needs 2..=8 rows"
        );
        let rows = u32::try_from(tokens.len())?;
        let (position, nonce) = {
            let mut state = self.state.lock().unwrap();
            let position = state.position;
            ensure!(
                position
                    .checked_add(rows)
                    .is_some_and(|end| end <= self.capacity),
                "GLM EXL3 graph verifier chunk exceeds sequence capacity"
            );
            state.nonce = state.nonce.wrapping_add(1).max(1);
            (position, state.nonce)
        };
        let schedule = Glm53TargetSchedule::new(Glm53TargetGeometry::exact(rows))?;
        let aligned_addr = self
            .wide_workspace_allocation
            .0
            .checked_add(255)
            .context("GLM wide workspace address overflow")?
            & !255;
        let padding = usize::try_from(aligned_addr - self.wide_workspace_allocation.0)?;
        let available = self
            .wide_workspace_bytes
            .checked_sub(padding)
            .context("GLM wide workspace allocation smaller than alignment padding")?;
        let workspace = Glm53BoundWorkspace::bind(
            &schedule.workspace,
            DevicePtr(aligned_addr),
            u64::try_from(available)?,
        )?;
        let dispatcher = Glm53Dispatcher::new_exl3_cached(
            &self.cached_kernels,
            rows,
            workspace,
            &self.hyper,
            GgmlIqBuffer {
                ptr: self.weights.output_norm.ptr(),
                bytes: self.weights.output_norm.bytes(),
            },
            self.scratch,
            self.captures,
            &self.weights.layers,
            &self.moe_tables,
            self.exl3_prefill_overlap.as_ref(),
            Glm53AttentionBinding {
                kda_states: self.kda_states.clone(),
                kda_conv: self.kda_conv.clone(),
                dsa_cache: self.dsa_cache.clone(),
                geometry: Glm53DsaLayerGeometry {
                    position,
                    capacity: self.capacity,
                    nonce,
                },
                prefix: self.prefix_commit,
            },
            &self.weights.lm_head,
            GgmlIqBuffer {
                ptr: self.logits,
                bytes: rows as usize * VOCAB as usize * 2,
            },
        )?;

        self.gpu.begin_capture(stream)?;
        let body_result = (|| -> Result<()> {
            self.embed_dflash_tokens(tokens, workspace.collapsed, stream)?;
            for event in schedule.events() {
                dispatcher
                    .dispatch(self.gpu.as_ref(), event, stream)
                    .with_context(|| format!("GLM EXL3 graph capture failed at {event:?}"))?;
            }
            self.commit_accepted(stream)
        })();
        if let Err(body_error) = body_result {
            let cleanup = self
                .gpu
                .end_capture(stream)
                .and_then(|graph| self.gpu.destroy_graph(graph));
            return match cleanup {
                Ok(()) => Err(body_error),
                Err(cleanup_error) => Err(body_error.context(format!(
                    "CUDA graph capture cleanup also failed: {cleanup_error:#}"
                ))),
            };
        }
        let graph = self.gpu.end_capture(stream)?;
        ensure!(
            graph.0 != 0,
            "GLM EXL3 graph capture returned a null handle"
        );
        let started = std::time::Instant::now();
        let replay_result = self
            .gpu
            .launch_graph(graph, stream)
            .and_then(|()| self.gpu.synchronize(stream));
        let replay_seconds = started.elapsed().as_secs_f64();
        let destroy_result = self.gpu.destroy_graph(graph);
        replay_result.context("GLM EXL3 graph replay")?;
        destroy_result.context("GLM EXL3 graph destroy")?;
        self.state.lock().unwrap().position = position + rows;
        Ok((self.logits, replay_seconds))
    }

    pub(super) fn verify_dflash2_scheduler(&self, tokens: &[u32], stream: u64) -> Result<Vec<u32>> {
        self.verify_dflash2_transaction(tokens, stream)
    }

    pub fn prefill_tokens(&self, tokens: &[u32], stream: u64) -> Result<DevicePtr> {
        ensure!(!tokens.is_empty(), "GLM EXL3 prefill needs a token");
        let mut logits = self.logits;
        for &token in tokens {
            logits = self.walk(token, stream)?;
        }
        Ok(logits)
    }

    pub fn argmax_host(&self, logits: DevicePtr) -> Result<u32> {
        let mut bytes = vec![0u8; VOCAB as usize * 2];
        self.copy_logits(logits, &mut bytes)?;
        argmax_bf16_row(&bytes)
    }

    pub fn argmax_host_on_stream(&self, logits: DevicePtr, stream: u64) -> Result<u32> {
        let mut bytes = vec![0u8; VOCAB as usize * 2];
        self.copy_policy_logits(logits, bytes.len(), &mut bytes, stream)?;
        argmax_bf16_row(&bytes)
    }

    pub fn argmax_rows_host(&self, logits: DevicePtr, rows: usize) -> Result<Vec<u32>> {
        ensure!(
            (1..=8).contains(&rows),
            "GLM EXL3 argmax rows must be 1..=8"
        );
        let row_bytes = VOCAB as usize * 2;
        let mut bytes = vec![0u8; rows * row_bytes];
        self.copy_logits(logits, &mut bytes)?;
        bytes.chunks_exact(row_bytes).map(argmax_bf16_row).collect()
    }

    pub(super) fn argmax_rows_device(
        &self,
        logits: DevicePtr,
        rows: usize,
        stream: u64,
    ) -> Result<Vec<u32>> {
        ensure!(
            (1..=DFLASH2_MAX_ROWS).contains(&rows),
            "GLM EXL3 device argmax rows must be 1..={DFLASH2_MAX_ROWS}"
        );
        let values = self
            .dflash2_argmax_allocation
            .offset(DFLASH2_ARGMAX_INDEX_BYTES);
        KernelLaunch::new(self.gpu.as_ref(), self.dflash2_argmax_kernel)
            .grid([u32::try_from(rows)?, 1, 1])
            .block([1024, 1, 1])
            .arg_ptr(logits)
            .arg_ptr(self.dflash2_argmax_allocation)
            .arg_ptr(values)
            .arg_u32(u32::try_from(rows)?)
            .arg_u32(VOCAB)
            .launch(stream)?;
        let mut receipt = [0u8; DFLASH2_ARGMAX_BYTES];
        self.gpu
            .copy_d2h_on_stream(self.dflash2_argmax_allocation, &mut receipt, stream)?;
        let mut indices = Vec::with_capacity(rows);
        for row in 0..rows {
            let index_offset = row * size_of::<u32>();
            let value_offset = DFLASH2_ARGMAX_INDEX_BYTES + row * size_of::<f32>();
            let index = u32::from_le_bytes(
                receipt[index_offset..index_offset + size_of::<u32>()]
                    .try_into()
                    .unwrap(),
            );
            let value = f32::from_le_bytes(
                receipt[value_offset..value_offset + size_of::<f32>()]
                    .try_into()
                    .unwrap(),
            );
            ensure!(
                index < VOCAB && value.is_finite(),
                "GLM EXL3 device argmax row {row} returned invalid index/value"
            );
            indices.push(index);
        }
        Ok(indices)
    }

    pub fn free(self) -> Result<()> {
        // Keep the complete model/backend lease through a failed or panicking
        // drafter fence. No field may be destructured or released before this.
        let this = super::dflash2_runtime::retain_until_drained(self, |model| {
            let guard = model.dflash2.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(runtime) = guard.as_ref() {
                runtime.drain_kv_prefix(model.gpu.as_ref())?;
            }
            Ok(())
        })?;
        let this = super::dflash2_runtime::retain_until_drained(this, |model| {
            model.ffn_graphs.drain(model.gpu.as_ref())
        })?;
        let this = super::dflash2_runtime::retain_until_drained(this, |model| {
            if let Some(overlap) = model.exl3_prefill_overlap.as_ref() {
                overlap.drain(model.gpu.as_ref())?;
            }
            Ok(())
        })?;
        if let Err(error) = this.clear_prepared_vision() {
            // This consuming API cannot return its owner. Retain all fields on
            // failed draining; no GPU/backend/store teardown may run underneath
            // in-flight work. Resources remain unreclaimed until process teardown.
            std::mem::forget(this);
            return Err(error.context(
                "GLM shutdown refused: device/model resources remain unreclaimed until process teardown"
            ));
        }
        if let Err(error) = this.release_prefill_capture_bank() {
            std::mem::forget(this);
            return Err(error.context(
                "GLM shutdown refused: capture bank/model resources remain unreclaimed until process teardown"
            ));
        }
        let Self {
            gpu,
            weights,
            native_store,
            device_store,
            arena,
            wide_workspace_allocation,
            scratch_allocation,
            moe_tables_allocation,
            logits,
            dflash2_argmax_allocation,
            dsa_verify_backup,
            exl3_prefill_overlap,
            dflash2,
            prefix_commit_allocation,
            ..
        } = this;
        if let Some(overlap) = exl3_prefill_overlap {
            overlap.free(gpu.as_ref())?;
        }
        if prefix_commit_allocation != DevicePtr::NULL {
            gpu.free(prefix_commit_allocation)?;
        }
        let backup = dsa_verify_backup
            .into_inner()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if backup != DevicePtr::NULL {
            gpu.free(backup)?;
        }
        if let Some(runtime) = dflash2
            .into_inner()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
        {
            runtime.free(gpu.as_ref())?;
        }
        gpu.free(logits)?;
        gpu.free(dflash2_argmax_allocation)?;
        gpu.free(wide_workspace_allocation)?;
        if moe_tables_allocation != DevicePtr::NULL {
            gpu.free(moe_tables_allocation)?;
        }
        gpu.free(scratch_allocation)?;
        gpu.free(arena)?;
        drop(weights);
        native_store.free(gpu.as_ref())?;
        device_store.free(gpu.as_ref()).map_err(|error| {
            anyhow::anyhow!("GLM EXL3 source store free failed: {:#}", error.failure())
        })
    }
}

fn argmax_bf16_row(row: &[u8]) -> Result<u32> {
    let mut best = (0u32, f32::NEG_INFINITY);
    for (index, pair) in row.chunks_exact(2).enumerate() {
        let value = half::bf16::from_bits(u16::from_le_bytes([pair[0], pair[1]])).to_f32();
        if value > best.1 {
            best = (index as u32, value);
        }
    }
    ensure!(best.1.is_finite(), "GLM EXL3 logits are non-finite");
    Ok(best.0)
}

fn bind_slot_state(plan: &Glm53ArenaPlan, arena: DevicePtr, slot: usize) -> Result<SlotBuffers> {
    const KDA_ORDINALS: usize = 34;
    const DSA_ORDINALS: usize = 11;
    const KDA_RECURRENT_ORDINAL_BYTES: u64 = 64 * 128 * 128 * 4;
    const CONV_BYTES: u64 = 3 * 8_192 * 4 * 4;
    const LATENT_ROW: u64 = 512 * 2;

    let slot_u64 = u64::try_from(slot)?;
    let batch = u64::from(plan.context.batch);
    ensure!(
        slot_u64 < batch,
        "GLM EXL3 slot {slot} exceeds arena batch {batch}"
    );
    let layout = super::t1_state_transaction::Glm53T1StateLayout::exact()
        .map_err(|error| anyhow::anyhow!("GLM T1 layout: {error:?}"))?;
    let t1 = plan.t1_transaction.offset_bytes;
    let context = &plan.context;
    let buf = |offset: u64, bytes: u64| -> Result<GgmlIqBuffer> {
        let ptr = DevicePtr(
            arena
                .0
                .checked_add(offset)
                .context("GLM EXL3 slot arena address overflow")?,
        );
        Ok(GgmlIqBuffer {
            ptr,
            bytes: usize::try_from(bytes)?,
        })
    };

    let kda_slot_span = KDA_ORDINALS as u64 * KDA_RECURRENT_ORDINAL_BYTES;
    let mut slot_context = *context;
    slot_context.kda_recurrent_f32.offset_bytes = context
        .kda_recurrent_f32
        .offset_bytes
        .checked_add(
            slot_u64
                .checked_mul(kda_slot_span)
                .context("GLM EXL3 KDA recurrent slot span overflow")?,
        )
        .context("GLM EXL3 KDA recurrent slot offset overflow")?;
    slot_context.kda_recurrent_f32.payload_bytes = kda_slot_span;
    slot_context.kda_recurrent_f32.allocation_bytes = kda_slot_span;
    let kda_states = (0..KDA_ORDINALS)
        .map(|ordinal| Glm53KdaScratchState::stage(arena, t1, &layout, &slot_context, ordinal))
        .collect::<Result<Vec<_>>>()?;

    let conv_slot_span = KDA_ORDINALS as u64 * CONV_BYTES;
    let conv_persistent = context
        .kda_conv_f32
        .offset_bytes
        .checked_add(
            slot_u64
                .checked_mul(conv_slot_span)
                .context("GLM EXL3 KDA conv slot span overflow")?,
        )
        .context("GLM EXL3 KDA conv slot offset overflow")?;
    let conv_staged = t1 + layout.kda_conv_f32.offset_bytes;
    let kda_conv = (0..KDA_ORDINALS)
        .map(|ordinal| {
            let step = ordinal as u64 * CONV_BYTES;
            Ok(Glm53KdaConvSlots {
                persistent_state_f32: buf(conv_persistent + step, CONV_BYTES)?,
                staged_state_f32: buf(conv_staged + step, CONV_BYTES)?,
                published_ends_u32: buf(
                    t1 + layout.published_ends_u32.offset_bytes + ordinal as u64 * 4,
                    4,
                )?,
                published_nonces_u64: buf(
                    t1 + layout.published_nonces_u64.offset_bytes + ordinal as u64 * 8,
                    8,
                )?,
                logical_lengths_u32: buf(
                    t1 + layout.logical_lengths_u32.offset_bytes + ordinal as u64 * 4,
                    4,
                )?,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let latent_per_slot = context.dsa_latent.payload_bytes / batch;
    let latent_per_layer = latent_per_slot / DSA_ORDINALS as u64;
    let scale_per_slot = context.dsa_latent_scales.payload_bytes / batch;
    let scale_per_layer = scale_per_slot / DSA_ORDINALS as u64;
    let pool_per_slot = context.dsa_pooled_index.payload_bytes / batch;
    let pool_per_layer = pool_per_slot / DSA_ORDINALS as u64;
    let val_per_slot = context.dsa_pool_validity.payload_bytes / batch;
    let val_per_layer = val_per_slot / DSA_ORDINALS as u64;
    let tail_keys_per_slot = context.dsa_tail_keys.payload_bytes / batch;
    let tail_gates_per_slot = context.dsa_tail_gates.payload_bytes / batch;
    let tail_val_per_slot = context.dsa_tail_validity.payload_bytes / batch;

    let dsa_cache = (0..DSA_ORDINALS)
        .map(|ordinal| {
            let ordinal = ordinal as u64;
            let latent_scales_f32 = if context.storage.uses_latent_scales() {
                Some(buf(
                    context.dsa_latent_scales.offset_bytes
                        + slot_u64 * scale_per_slot
                        + ordinal * scale_per_layer,
                    scale_per_layer,
                )?)
            } else {
                None
            };
            Ok(Glm53DsaCacheSlots {
                latent_cache_bf16: buf(
                    context.dsa_latent.offset_bytes
                        + slot_u64 * latent_per_slot
                        + ordinal * latent_per_layer,
                    latent_per_layer,
                )?,
                latent_scales_f32,
                latent_overlay_bf16: buf(
                    t1 + layout.dsa_latent_overlay.offset_bytes + ordinal * LATENT_ROW,
                    LATENT_ROW,
                )?,
                pool_keys_bf16: buf(
                    context.dsa_pooled_index.offset_bytes
                        + slot_u64 * pool_per_slot
                        + ordinal * pool_per_layer,
                    pool_per_layer,
                )?,
                pool_validity_u8: buf(
                    context.dsa_pool_validity.offset_bytes
                        + slot_u64 * val_per_slot
                        + ordinal * val_per_layer,
                    val_per_layer,
                )?,
                prior_tail_keys_bf16: buf(
                    context.dsa_tail_keys.offset_bytes
                        + slot_u64 * tail_keys_per_slot
                        + ordinal * 3 * 128 * 2,
                    3 * 128 * 2,
                )?,
                prior_tail_gates_bf16: buf(
                    context.dsa_tail_gates.offset_bytes
                        + slot_u64 * tail_gates_per_slot
                        + ordinal * 3 * 128 * 2,
                    3 * 128 * 2,
                )?,
                prior_tail_validity_u8: buf(
                    context.dsa_tail_validity.offset_bytes
                        + slot_u64 * tail_val_per_slot
                        + ordinal * 3,
                    3,
                )?,
                out_tail_validity_u8: buf(
                    t1 + layout.dsa_pool_tail_overlay.offset_bytes + ordinal * 3,
                    3,
                )?,
                sequence_lengths_u32: buf(
                    t1 + layout.logical_lengths_u32.offset_bytes
                        + (KDA_ORDINALS as u64 + ordinal) * 4,
                    4,
                )?,
                query_positions_u32: buf(
                    t1 + layout.published_ends_u32.offset_bytes
                        + (KDA_ORDINALS as u64 + ordinal) * 4,
                    4,
                )?,
                query_validity_u8: buf(
                    t1 + layout.dsa_pool_tail_overlay.offset_bytes
                        + (DSA_ORDINALS as u64 + ordinal) * 3,
                    1,
                )?,
                published_ends_u32: buf(
                    t1 + layout.published_ends_u32.offset_bytes
                        + (KDA_ORDINALS as u64 + DSA_ORDINALS as u64 + ordinal) * 4,
                    4,
                )?,
                published_nonces_u64: buf(
                    t1 + layout.published_nonces_u64.offset_bytes
                        + (KDA_ORDINALS as u64 + ordinal) * 8,
                    8,
                )?,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    Ok(SlotBuffers {
        kda_states,
        kda_conv,
        dsa_cache,
    })
}

fn build_moe_pointer_tables(
    gpu: &dyn GpuBackend,
    weights: &Glm53Exl3TargetWeights,
) -> Result<(DevicePtr, Vec<Option<Glm53Exl3MoePointerTables>>)> {
    const EXPERTS: usize = 288;
    const TABLE_BYTES: usize = EXPERTS * size_of::<u64>();
    const TABLES_PER_LAYER: usize = 9;

    let moe_layers = weights
        .layers
        .iter()
        .filter(|layer| {
            matches!(
                &layer.ffn,
                Glm53Exl3FfnWeights::Moe(moe) if moe.custom_routed.is_none()
            )
        })
        .count();
    if moe_layers == 0 {
        return Ok((DevicePtr::NULL, vec![None; weights.layers.len()]));
    }
    let total = moe_layers
        .checked_mul(TABLES_PER_LAYER * TABLE_BYTES)
        .context("GLM EXL3 MoE pointer table extent overflow")?;
    let mut host = Vec::with_capacity(total);
    let mut offsets = Vec::with_capacity(weights.layers.len());
    for layer in &weights.layers {
        let Glm53Exl3FfnWeights::Moe(moe) = &layer.ffn else {
            offsets.push(None);
            continue;
        };
        if moe.custom_routed.is_some() {
            offsets.push(None);
            continue;
        }
        ensure!(
            moe.experts.len() == EXPERTS,
            "GLM EXL3 MoE expert census drift"
        );
        let layer_bits = moe.experts[0].gate.bits();
        ensure!(
            matches!(layer_bits, 2..=4),
            "GLM EXL3 fused MoE admits uniform per-layer K2, K3, or K4 experts, got K{layer_bits}"
        );
        for expert in &moe.experts {
            ensure!(
                expert.gate.bits() == layer_bits
                    && expert.up.bits() == layer_bits
                    && expert.down.bits() == layer_bits,
                "GLM EXL3 fused MoE requires uniform per-layer K{layer_bits} experts (got gate=K{}, up=K{}, down=K{})",
                expert.gate.bits(),
                expert.up.bits(),
                expert.down.bits()
            );
        }
        let base = host.len();
        for select in [
            |expert: &crate::weight_loader::Glm53Exl3ExpertWeights| expert.gate.trellis_buffer(),
            |expert: &crate::weight_loader::Glm53Exl3ExpertWeights| expert.gate.scale_in_buffer(),
            |expert: &crate::weight_loader::Glm53Exl3ExpertWeights| expert.gate.scale_out_buffer(),
            |expert: &crate::weight_loader::Glm53Exl3ExpertWeights| expert.up.trellis_buffer(),
            |expert: &crate::weight_loader::Glm53Exl3ExpertWeights| expert.up.scale_in_buffer(),
            |expert: &crate::weight_loader::Glm53Exl3ExpertWeights| expert.up.scale_out_buffer(),
            |expert: &crate::weight_loader::Glm53Exl3ExpertWeights| expert.down.trellis_buffer(),
            |expert: &crate::weight_loader::Glm53Exl3ExpertWeights| expert.down.scale_in_buffer(),
            |expert: &crate::weight_loader::Glm53Exl3ExpertWeights| expert.down.scale_out_buffer(),
        ] {
            for expert in &moe.experts {
                host.extend_from_slice(&select(expert).ptr.0.to_le_bytes());
            }
        }
        offsets.push(Some((base, layer_bits)));
    }
    ensure!(
        host.len() == total,
        "GLM EXL3 MoE pointer table packing drift"
    );
    let allocation = gpu.alloc(total)?;
    if let Err(error) = gpu.copy_h2d(&host, allocation) {
        let _ = gpu.free(allocation);
        return Err(error).context("GLM EXL3 MoE pointer table upload");
    }
    let table = |base: usize, index: usize| Glm53Exl3Buffer {
        ptr: DevicePtr(allocation.0 + (base + index * TABLE_BYTES) as u64),
        bytes: TABLE_BYTES,
    };
    let tables = offsets
        .into_iter()
        .map(|offset| {
            offset.map(|(base, expert_bits)| Glm53Exl3MoePointerTables {
                expert_bits,
                gate_trellis: table(base, 0),
                gate_suh: table(base, 1),
                gate_svh: table(base, 2),
                up_trellis: table(base, 3),
                up_suh: table(base, 4),
                up_svh: table(base, 5),
                down_trellis: table(base, 6),
                down_suh: table(base, 7),
                down_svh: table(base, 8),
            })
        })
        .collect();
    Ok((allocation, tables))
}

#[cfg(test)]
mod vision_splice_tests {
    use super::*;

    const KDA_CUDA: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../kernels/gb10/glm5.3-flash/iq3/glm53_kda.cu"
    ));

    #[test]
    fn dflash2_device_argmax_selector_is_exact_and_default_on() {
        assert!(dflash2_device_argmax_enabled_from(None).unwrap());
        assert!(dflash2_device_argmax_enabled_from(Some("1")).unwrap());
        assert!(!dflash2_device_argmax_enabled_from(Some("0")).unwrap());
        assert!(dflash2_device_argmax_enabled_from(Some("")).is_err());
        assert!(dflash2_device_argmax_enabled_from(Some("true")).is_err());
    }

    #[test]
    fn dflash2_rows_argmax_cuda_preserves_first_index_and_reports_finite_max() {
        let signature = "atlas_glm53_argmax_bf16_rows(\n        const __nv_bfloat16 * __restrict__ logits,\n        unsigned int * __restrict__ out_indices,\n        float * __restrict__ out_values,\n        unsigned int rows, unsigned int columns)";
        assert!(KDA_CUDA.contains(signature));
        assert!(KDA_CUDA.contains("candidate == best && candidate_index < best_index"));
        assert!(KDA_CUDA.contains("out_indices[row] = shared_indices[0];"));
        assert!(KDA_CUDA.contains("out_values[row] = shared_values[0];"));
        let host = include_str!("target_model_exl3.rs");
        let device = host
            .split("fn argmax_rows_device")
            .nth(1)
            .expect("device argmax body");
        assert!(device.contains("copy_d2h_on_stream"));
    }

    #[test]
    fn external_embedding_extent_is_exact_bf16_h4096() {
        let row_bytes = HIDDEN as usize * 2;
        assert_eq!(
            external_embedding_rows(Glm53Exl3Buffer {
                ptr: DevicePtr(1),
                bytes: 16 * row_bytes,
            })
            .unwrap(),
            16
        );
        assert!(
            external_embedding_rows(Glm53Exl3Buffer {
                ptr: DevicePtr::NULL,
                bytes: row_bytes,
            })
            .is_err()
        );
        assert!(
            external_embedding_rows(Glm53Exl3Buffer {
                ptr: DevicePtr(1),
                bytes: row_bytes - 2,
            })
            .is_err()
        );
    }
}
