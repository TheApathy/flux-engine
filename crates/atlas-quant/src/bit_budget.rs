// SPDX-License-Identifier: AGPL-3.0-only

//! KL-guided mixed-bit (`k2/k3/k4`) per-layer / per-tensor bit-budget allocator.
//!
//! Given measured per-layer `(rate, bytes, kl_divergence)` tables from offline
//! sensitivity sweeps, selects the exact per-layer rate assignment that minimizes
//! total KL divergence subject to a hard memory budget (`target_bytes`), using
//! convex Pareto hull pruning + marginal `ΔKL / Δbytes` steepest-descent upgrades.

use std::fmt::Write as _;

use thiserror::Error;

use crate::trellis::TrellisRate;

/// Errors raised while solving a mixed-bit budget plan.
#[derive(Debug, Error)]
pub enum BitBudgetError {
    /// Candidate list was empty.
    #[error("bit-budget allocator requires at least one layer candidate")]
    EmptyCandidates,
    /// One layer had no valid rate options.
    #[error("layer '{0}' has no rate options")]
    EmptyOptions(String),
    /// Even picking the smallest rate on every layer exceeds `target_bytes`.
    #[error(
        "infeasible byte budget: minimum possible size is {min_bytes} bytes, target is {target_bytes} bytes"
    )]
    InfeasibleBudget {
        /// Sum of smallest byte option per layer.
        min_bytes: u64,
        /// Caller-requested hard cap.
        target_bytes: u64,
    },
    /// Invalid non-finite or negative KL measurement.
    #[error("layer '{layer_id}' rate {rate} has invalid KL divergence {kl}")]
    InvalidKl {
        /// Layer identifier.
        layer_id: String,
        /// Rate label.
        rate: TrellisRate,
        /// Invalid value.
        kl: f64,
    },
}

/// One candidate quantization option for a layer or tensor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerRateOption {
    /// Trellis rate (`k2`, `k2.5`, `k3`, `k3.25`, `k3.5`, `k4`, `k5`).
    pub rate: TrellisRate,
    /// Exact encoded storage size in bytes at this rate.
    pub bytes: u64,
    /// Measured KL divergence (nats) vs full-precision reference when this layer uses `rate`.
    pub kl_divergence: f64,
}

/// All candidate rate options for one layer or tensor group.
#[derive(Clone, Debug)]
pub struct LayerBudgetCandidate {
    /// Canonical layer or tensor identifier (e.g. `"layer_00.moe"` or `"model.layers.0.mlp"`).
    pub layer_id: String,
    /// Logical weight count in this layer/tensor (used to compute average bpw).
    pub num_weights: u64,
    /// Available rate options (order-independent).
    pub options: Vec<LayerRateOption>,
}

/// Chosen rate assignment for one layer in a [`MixedBitBudgetPlan`].
#[derive(Clone, Debug, PartialEq)]
pub struct LayerAllocation {
    /// Layer identifier.
    pub layer_id: String,
    /// Selected trellis rate.
    pub rate: TrellisRate,
    /// Encoded size in bytes.
    pub bytes: u64,
    /// Associated KL divergence contribution (nats).
    pub kl_divergence: f64,
}

/// Solved mixed-bit quantization plan minimizing total KL divergence within a hard byte budget.
#[derive(Clone, Debug)]
pub struct MixedBitBudgetPlan {
    /// Hard byte budget provided by the caller.
    pub target_bytes: u64,
    /// Total allocated bytes (`<= target_bytes`).
    pub total_bytes: u64,
    /// Total weight count across all layers.
    pub total_weights: u64,
    /// Effective average bits per weight (`total_bytes * 8 / total_weights`).
    pub average_bpw: f64,
    /// Sum of selected per-layer KL divergences (nats).
    pub total_kl: f64,
    /// Per-layer rate assignments in original candidate order.
    pub allocations: Vec<LayerAllocation>,
}

impl MixedBitBudgetPlan {
    /// Serialize this plan into a manifest-ready JSON width profile string
    /// consumable by FQ4, QTIP, and EXL3 loaders without external JSON crate deps.
    #[must_use]
    pub fn to_width_profile_json(&self, profile_name: &str) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "{{");
        let _ = writeln!(out, "  \"profile\": \"{}\",", escape_json(profile_name));
        let _ = writeln!(out, "  \"target_bytes\": {},", self.target_bytes);
        let _ = writeln!(out, "  \"total_bytes\": {},", self.total_bytes);
        let _ = writeln!(out, "  \"average_bpw\": {:.4},", self.average_bpw);
        let _ = writeln!(out, "  \"total_kl\": {:.6},", self.total_kl);
        let _ = writeln!(out, "  \"layers\": [");
        for (i, alloc) in self.allocations.iter().enumerate() {
            let comma = if i + 1 < self.allocations.len() {
                ","
            } else {
                ""
            };
            let _ = writeln!(
                out,
                "    {{\"layer_id\": \"{}\", \"rate\": \"{}\", \"bytes\": {}, \"kl\": {:.6}}}{}",
                escape_json(&alloc.layer_id),
                alloc.rate.label(),
                alloc.bytes,
                alloc.kl_divergence,
                comma
            );
        }
        let _ = writeln!(out, "  ]");
        let _ = write!(out, "}}");
        out
    }
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0C' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

/// Filter a layer's options to its lower-convex Pareto frontier in `(bytes, kl)` space:
/// strictly increasing `bytes`, strictly decreasing `kl`, and monotonically decreasing
/// marginal gain `(-Δkl / Δbytes)`.
fn convex_pareto_frontier(options: &[LayerRateOption]) -> Vec<LayerRateOption> {
    let mut sorted = options.to_vec();
    sorted.sort_by(|a, b| {
        a.bytes
            .cmp(&b.bytes)
            .then_with(|| a.kl_divergence.total_cmp(&b.kl_divergence))
    });

    // Keep strictly Pareto-improving points (smallest KL for equal bytes, strictly lower KL for larger bytes).
    let mut pareto: Vec<LayerRateOption> = Vec::with_capacity(sorted.len());
    for opt in sorted {
        if let Some(last) = pareto.last() {
            if opt.bytes == last.bytes {
                continue;
            }
            if opt.kl_divergence >= last.kl_divergence {
                continue;
            }
        }
        pareto.push(opt);
    }

    // Lower convex hull: discard interior points whose upgrade slope is worse than the next segment.
    let mut hull: Vec<LayerRateOption> = Vec::with_capacity(pareto.len());
    for opt in pareto {
        while hull.len() >= 2 {
            let a = hull[hull.len() - 2];
            let b = hull[hull.len() - 1];
            let slope_ab = (a.kl_divergence - b.kl_divergence) / (b.bytes - a.bytes) as f64;
            let slope_bc = (b.kl_divergence - opt.kl_divergence) / (opt.bytes - b.bytes) as f64;
            if slope_bc >= slope_ab {
                hull.pop();
            } else {
                break;
            }
        }
        hull.push(opt);
    }
    hull
}

/// Solve the KL-guided mixed-bit allocation problem for a target byte budget.
///
/// Starts each layer at its minimum-byte option and repeatedly applies the highest
/// marginal `(-ΔKL / Δbytes)` feasible upgrade along each layer's lower-convex Pareto
/// frontier until no further upgrade fits within `target_bytes`.
pub fn allocate_kl_guided_budget(
    candidates: &[LayerBudgetCandidate],
    target_bytes: u64,
) -> Result<MixedBitBudgetPlan, BitBudgetError> {
    if candidates.is_empty() {
        return Err(BitBudgetError::EmptyCandidates);
    }

    let mut frontiers: Vec<Vec<LayerRateOption>> = Vec::with_capacity(candidates.len());
    let mut min_bytes: u64 = 0;
    let mut total_weights: u64 = 0;

    for cand in candidates {
        if cand.options.is_empty() {
            return Err(BitBudgetError::EmptyOptions(cand.layer_id.clone()));
        }
        for opt in &cand.options {
            if !opt.kl_divergence.is_finite() || opt.kl_divergence < 0.0 {
                return Err(BitBudgetError::InvalidKl {
                    layer_id: cand.layer_id.clone(),
                    rate: opt.rate,
                    kl: opt.kl_divergence,
                });
            }
        }
        let hull = convex_pareto_frontier(&cand.options);
        min_bytes =
            min_bytes
                .checked_add(hull[0].bytes)
                .ok_or(BitBudgetError::InfeasibleBudget {
                    min_bytes: u64::MAX,
                    target_bytes,
                })?;
        total_weights = total_weights.saturating_add(cand.num_weights);
        frontiers.push(hull);
    }

    if min_bytes > target_bytes {
        return Err(BitBudgetError::InfeasibleBudget {
            min_bytes,
            target_bytes,
        });
    }

    let mut chosen_idx = vec![0usize; candidates.len()];
    let mut used_bytes = min_bytes;

    // Repeatedly pick the steepest feasible (-ΔKL / Δbytes) upgrade step.
    loop {
        let mut best: Option<(usize, usize, f64, u64, u64)> = None; // (layer, next_idx, slope, delta_bytes, next_used)
        for (layer_i, hull) in frontiers.iter().enumerate() {
            let cur_i = chosen_idx[layer_i];
            let cur = hull[cur_i];
            // Check next step on hull (hull has strictly increasing bytes, so check cur_i + 1).
            if cur_i + 1 < hull.len() {
                let next = hull[cur_i + 1];
                let delta_bytes = next.bytes - cur.bytes;
                if let Some(next_used) = used_bytes.checked_add(delta_bytes)
                    && next_used <= target_bytes
                {
                    let slope = (cur.kl_divergence - next.kl_divergence) / delta_bytes as f64;
                    let is_better = match best {
                        None => true,
                        Some((_, _, best_slope, best_db, _)) => {
                            slope > best_slope
                                || ((slope - best_slope).abs() <= f64::EPSILON
                                    && delta_bytes < best_db)
                        }
                    };
                    if is_better {
                        best = Some((layer_i, cur_i + 1, slope, delta_bytes, next_used));
                    }
                }
            }
        }
        let Some((layer_i, next_i, _, _, next_used)) = best else {
            break;
        };
        chosen_idx[layer_i] = next_i;
        used_bytes = next_used;
    }

    let mut allocations = Vec::with_capacity(candidates.len());
    let mut total_kl = 0.0f64;
    for (i, cand) in candidates.iter().enumerate() {
        let opt = frontiers[i][chosen_idx[i]];
        total_kl += opt.kl_divergence;
        allocations.push(LayerAllocation {
            layer_id: cand.layer_id.clone(),
            rate: opt.rate,
            bytes: opt.bytes,
            kl_divergence: opt.kl_divergence,
        });
    }

    let average_bpw = if total_weights == 0 {
        0.0
    } else {
        (used_bytes as f64 * 8.0) / total_weights as f64
    };

    Ok(MixedBitBudgetPlan {
        target_bytes,
        total_bytes: used_bytes,
        total_weights,
        average_bpw,
        total_kl,
        allocations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_layer(id: &str, sensitivity: f64) -> LayerBudgetCandidate {
        let n = 1_000_000u64;
        LayerBudgetCandidate {
            layer_id: id.to_string(),
            num_weights: n,
            options: vec![
                LayerRateOption {
                    rate: TrellisRate::K2,
                    bytes: 250_000,
                    kl_divergence: 0.08 * sensitivity,
                },
                LayerRateOption {
                    rate: TrellisRate::K3,
                    bytes: 375_000,
                    kl_divergence: 0.02 * sensitivity,
                },
                LayerRateOption {
                    rate: TrellisRate::K4,
                    bytes: 500_000,
                    kl_divergence: 0.004 * sensitivity,
                },
            ],
        }
    }

    #[test]
    fn allocator_protects_high_kl_sensitivity_layers_within_budget() {
        // Layer 0 (early) and Layer 3 (late) have 5x higher KL sensitivity than middle layers.
        let cands = vec![
            make_layer("layer_00", 5.0),
            make_layer("layer_01", 1.0),
            make_layer("layer_02", 1.0),
            make_layer("layer_03", 5.0),
        ];
        // Min = 1_000_000 B (all K2 = 2.0 bpw). Budget = 1_500_000 B (3.0 bpw average).
        let plan = allocate_kl_guided_budget(&cands, 1_500_000).unwrap();
        assert_eq!(plan.total_bytes, 1_500_000);
        assert!((plan.average_bpw - 3.0).abs() < 1e-6);

        // Sensitive edge layers should receive K4 (4.0 bpw), middle layers K2 (2.0 bpw)!
        assert_eq!(plan.allocations[0].rate, TrellisRate::K4);
        assert_eq!(plan.allocations[1].rate, TrellisRate::K2);
        assert_eq!(plan.allocations[2].rate, TrellisRate::K2);
        assert_eq!(plan.allocations[3].rate, TrellisRate::K4);

        let json = plan.to_width_profile_json("gb10-3bpw-mixed");
        assert!(json.contains("\"profile\": \"gb10-3bpw-mixed\""));
        assert!(json.contains("\"rate\": \"k4\""));
        assert!(json.contains("\"rate\": \"k2\""));
    }

    #[test]
    fn allocator_rejects_infeasible_budget_and_invalid_kl() {
        let cands = vec![make_layer("layer_00", 1.0), make_layer("layer_01", 1.0)];
        let err = allocate_kl_guided_budget(&cands, 400_000).unwrap_err();
        assert!(matches!(err, BitBudgetError::InfeasibleBudget { .. }));

        let bad = vec![LayerBudgetCandidate {
            layer_id: "bad".into(),
            num_weights: 100,
            options: vec![LayerRateOption {
                rate: TrellisRate::K2,
                bytes: 25,
                kl_divergence: -0.1,
            }],
        }];
        assert!(matches!(
            allocate_kl_guided_budget(&bad, 100),
            Err(BitBudgetError::InvalidKl { .. })
        ));
    }

    #[test]
    fn allocator_prevents_u64_overflow_and_escapes_json_controls() {
        let candidates = vec![
            LayerBudgetCandidate {
                layer_id: "l0\x01".into(),
                num_weights: 100,
                options: vec![LayerRateOption {
                    rate: TrellisRate::K2,
                    bytes: u64::MAX - 10,
                    kl_divergence: 1.0,
                }],
            },
            LayerBudgetCandidate {
                layer_id: "l1".into(),
                num_weights: 100,
                options: vec![
                    LayerRateOption {
                        rate: TrellisRate::K2,
                        bytes: 5,
                        kl_divergence: 1.0,
                    },
                    LayerRateOption {
                        rate: TrellisRate::K3,
                        bytes: 15,
                        kl_divergence: 0.5,
                    },
                ],
            },
        ];
        // Upgrade l1 K2->K3 would overflow u64::MAX; must stay at K2 without panic or wrap.
        let plan = allocate_kl_guided_budget(&candidates, u64::MAX).expect("valid min_bytes");
        assert_eq!(plan.total_bytes, u64::MAX - 5);
        assert_eq!(plan.allocations[1].rate, TrellisRate::K2);

        // Minimum bytes overflowing u64 must be rejected as infeasible.
        let overflow_min = vec![
            LayerBudgetCandidate {
                layer_id: "a".into(),
                num_weights: 10,
                options: vec![LayerRateOption {
                    rate: TrellisRate::K2,
                    bytes: u64::MAX - 5,
                    kl_divergence: 1.0,
                }],
            },
            LayerBudgetCandidate {
                layer_id: "b".into(),
                num_weights: 10,
                options: vec![LayerRateOption {
                    rate: TrellisRate::K2,
                    bytes: 10,
                    kl_divergence: 1.0,
                }],
            },
        ];
        assert!(matches!(
            allocate_kl_guided_budget(&overflow_min, u64::MAX),
            Err(BitBudgetError::InfeasibleBudget { .. })
        ));

        let json = plan.to_width_profile_json("prof\x00\x1fx");
        assert!(
            !json
                .bytes()
                .any(|b| b < 0x20 && !matches!(b, b'\n' | b'\r' | b'\t'))
        );
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid RFC 8259 JSON");
        assert_eq!(parsed["profile"].as_str(), Some("prof\x00\x1fx"));
        assert_eq!(parsed["layers"][0]["layer_id"].as_str(), Some("l0\x01"));
    }
}
