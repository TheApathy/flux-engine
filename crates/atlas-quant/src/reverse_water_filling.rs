// SPDX-License-Identifier: AGPL-3.0-only

//! Theorem #4: Shannon Reverse Water-Filling Bit Allocation Across Experts & Layers.
//!
//! Solves continuous reverse water-filling `b_i*(μ) = clip(0.5 * log2(λ_i / μ), b_min, b_max)`
//! by bisection on Lagrange multiplier `μ > 0`, then projects onto discrete QTIP `bits_x2`
//! rates `{4, 5, 6, 7, 8, 10}` using steepest marginal distortion reduction within a hard
//! byte budget and emits `qtip_expert_bits_x2` (`U8 [E]`) + `qtip_w{13,2}_expert_offsets`
//! (`U64 [E + 1]`).

use thiserror::Error;

/// Valid discrete QTIP half-bit widths (`bits_x2 ∈ {4, 5, 6, 7, 8, 10}` -> `2.0..=5.0` bpw).
pub const QTIP_ALLOWED_BITS_X2: [u8; 6] = [4, 5, 6, 7, 8, 10];

/// Errors produced by reverse water-filling bit allocation.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum WaterFillingError {
    /// No units provided or weights/sensitivities mismatched.
    #[error("invalid water-filling input: {0}")]
    InvalidInput(&'static str),
    /// Target byte or bit budget is below minimum possible or above maximum possible.
    #[error("infeasible budget: target {target}, feasible range [{min}, {max}]")]
    InfeasibleBudget {
        /// Requested target.
        target: f64,
        /// Minimum feasible budget.
        min: f64,
        /// Maximum feasible budget.
        max: f64,
    },
}

/// One layer or routed expert unit for reverse water-filling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaterFillingUnit {
    /// Weight parameter count `w_i`.
    pub num_weights: u64,
    /// Sensitivity `λ_i = π_i * tr(H_i) * tr(G_out)` (`> 0`).
    pub sensitivity: f64,
}

/// Continuous reverse water-filling solution.
#[derive(Debug, Clone, PartialEq)]
pub struct ContinuousWaterFillPlan {
    /// Solved Lagrange multiplier `μ > 0`.
    pub mu: f64,
    /// Continuous bit-width `b_i*` per unit.
    pub bits: Vec<f64>,
    /// Total theoretical rate-distortion proxy `sum_i w_i * λ_i * 2^{-2 b_i}`.
    pub total_distortion: f64,
}

/// Discrete QTIP `bits_x2` allocation + variable-stride expert byte offsets.
#[derive(Debug, Clone, PartialEq)]
pub struct DiscreteExpertBitPlan {
    /// Chosen `bits_x2` (`4, 5, 6, 7, 8, or 10`) per unit/expert.
    pub expert_bits_x2: Vec<u8>,
    /// Byte offsets `[E + 1]` into packed variable-stride quantized buffer.
    pub expert_offsets: Vec<u64>,
    /// Total allocated payload bytes (`<= target_bytes`).
    pub total_bytes: u64,
    /// Total rate-distortion proxy `sum_i w_i * λ_i * 2^{-2 b_i}`.
    pub total_distortion: f64,
}

/// Solve continuous Shannon reverse water-filling via bisection on `μ > 0`.
///
/// # Errors
/// Returns [`WaterFillingError`] if units are empty, contain non-positive weights/sensitivities,
/// or `target_avg_bpw` lies outside `[b_min, b_max]`.
pub fn solve_continuous_water_filling(
    units: &[WaterFillingUnit],
    target_avg_bpw: f64,
    b_min: f64,
    b_max: f64,
) -> Result<ContinuousWaterFillPlan, WaterFillingError> {
    if units.is_empty() {
        return Err(WaterFillingError::InvalidInput("empty unit list"));
    }
    if !target_avg_bpw.is_finite() || !b_min.is_finite() || !b_max.is_finite() || b_min >= b_max {
        return Err(WaterFillingError::InvalidInput("invalid bit bounds"));
    }
    if target_avg_bpw < b_min - 1e-12 || target_avg_bpw > b_max + 1e-12 {
        return Err(WaterFillingError::InfeasibleBudget {
            target: target_avg_bpw,
            min: b_min,
            max: b_max,
        });
    }

    let mut total_w = 0.0_f64;
    let mut lam_min = f64::INFINITY;
    let mut lam_max = 0.0_f64;
    for u in units {
        if u.num_weights == 0 || !u.sensitivity.is_finite() || u.sensitivity <= 0.0 {
            return Err(WaterFillingError::InvalidInput(
                "unit weights and sensitivities must be finite and > 0",
            ));
        }
        total_w += u.num_weights as f64;
        lam_min = lam_min.min(u.sensitivity);
        lam_max = lam_max.max(u.sensitivity);
    }

    let target_clamped = target_avg_bpw.clamp(b_min, b_max);
    // Bisect in log2(μ) space so b_i(log2_μ) = clip(0.5 * (log2(λ_i) - log2_μ), b_min, b_max).
    // When log2_μ <= log2(λ_min) - 2*b_max, all b_i = b_max.
    // When log2_μ >= log2(λ_max) - 2*b_min, all b_i = b_min.
    let log2_lams: Vec<f64> = units.iter().map(|u| u.sensitivity.log2()).collect();
    let mut lo = lam_min.log2() - 2.0 * b_max - 1.0;
    let mut hi = lam_max.log2() - 2.0 * b_min + 1.0;

    let avg_bits = |log2_mu: f64| -> f64 {
        let mut sum = 0.0_f64;
        for (u, &log2_lam) in units.iter().zip(log2_lams.iter()) {
            let b = (0.5 * (log2_lam - log2_mu)).clamp(b_min, b_max);
            sum += (u.num_weights as f64) * b;
        }
        sum / total_w
    };

    for _ in 0..100 {
        let mid = 0.5 * lo + 0.5 * hi;
        if avg_bits(mid) > target_clamped {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let log2_mu = 0.5 * lo + 0.5 * hi;
    let mu = log2_mu.exp2();
    let mut bits = Vec::with_capacity(units.len());
    let mut total_distortion = 0.0_f64;
    for (u, &log2_lam) in units.iter().zip(log2_lams.iter()) {
        let b = (0.5 * (log2_lam - log2_mu)).clamp(b_min, b_max);
        bits.push(b);
        total_distortion += (u.num_weights as f64) * u.sensitivity * 2.0_f64.powf(-2.0 * b);
    }

    Ok(ContinuousWaterFillPlan {
        mu,
        bits,
        total_distortion,
    })
}

/// Exact packed byte size for `num_weights` quantized at `bits_x2` (`4..=10`).
#[inline]
#[must_use]
pub const fn qtip_packed_bytes(num_weights: u64, bits_x2: u8) -> u64 {
    (num_weights.saturating_mul(bits_x2 as u64)).div_ceil(16)
}

/// Project sensitivities onto discrete QTIP `bits_x2 ∈ {4, 5, 6, 7, 8, 10}` within `target_bytes`.
///
/// Uses continuous reverse water-filling initialization clamped to `{4..=10}`, then greedily
/// upgrades/downgrades along steepest `-Δdistortion / Δbytes` until `total_bytes <= target_bytes`
/// and no budget-feasible distortion-reducing upgrade remains.
///
/// # Errors
/// Returns [`WaterFillingError`] if inputs are invalid or minimum `bits_x2 = 4` exceeds `target_bytes`.
pub fn allocate_discrete_qtip_bits(
    units: &[WaterFillingUnit],
    target_bytes: u64,
) -> Result<DiscreteExpertBitPlan, WaterFillingError> {
    if units.is_empty() {
        return Err(WaterFillingError::InvalidInput("empty unit list"));
    }
    let mut min_bytes = 0u64;
    let mut min_bytes_overflow = false;
    let mut min_bytes_f64 = 0.0_f64;
    let mut max_bytes_f64 = 0.0_f64;
    let mut total_w_f64 = 0.0_f64;
    for u in units {
        if u.num_weights == 0 || !u.sensitivity.is_finite() || u.sensitivity <= 0.0 {
            return Err(WaterFillingError::InvalidInput(
                "unit weights and sensitivities must be finite and > 0",
            ));
        }
        let b_min_u = qtip_packed_bytes(u.num_weights, 4);
        let b_max_u = qtip_packed_bytes(u.num_weights, 10);
        match min_bytes.checked_add(b_min_u) {
            Some(next) => min_bytes = next,
            None => min_bytes_overflow = true,
        }
        min_bytes_f64 += b_min_u as f64;
        max_bytes_f64 += b_max_u as f64;
        total_w_f64 += u.num_weights as f64;
    }
    if min_bytes_overflow || target_bytes < min_bytes {
        return Err(WaterFillingError::InfeasibleBudget {
            target: target_bytes as f64,
            min: min_bytes_f64,
            max: max_bytes_f64,
        });
    }

    let target_avg_bpw = ((target_bytes as f64) * 8.0 / total_w_f64).clamp(2.0, 5.0);
    let cont = solve_continuous_water_filling(units, target_avg_bpw, 2.0, 5.0)?;

    // Map each continuous b_i to the largest allowed bits_x2 index <= 2 * b_i.
    let mut idx: Vec<usize> = cont
        .bits
        .iter()
        .map(|&b| {
            let bx2 = 2.0 * b;
            let mut chosen = 0usize;
            for (k, &cand) in QTIP_ALLOWED_BITS_X2.iter().enumerate() {
                if f64::from(cand) <= bx2 + 1e-9 {
                    chosen = k;
                }
            }
            chosen
        })
        .collect();

    let mut used_bytes_u128: u128 =
        units
            .iter()
            .zip(idx.iter())
            .try_fold(0u128, |acc, (u, &k)| {
                acc.checked_add(u128::from(qtip_packed_bytes(
                    u.num_weights,
                    QTIP_ALLOWED_BITS_X2[k],
                )))
                .ok_or(WaterFillingError::InvalidInput("byte count overflow"))
            })?;

    // If rounding overshot target_bytes, greedily downgrade smallest marginal distortion increase.
    // Search downward for the largest `prev_k < cur_k` with strictly smaller packed byte count so
    // adjacent rates that round to identical byte sizes cannot stall above `target_bytes`.
    while used_bytes_u128 > u128::from(target_bytes) {
        let mut best: Option<(usize, usize, f64, u64)> = None;
        for (i, u) in units.iter().enumerate() {
            let cur_k = idx[i];
            if cur_k == 0 {
                continue;
            }
            let cur_bx2 = QTIP_ALLOWED_BITS_X2[cur_k];
            let cur_bytes = qtip_packed_bytes(u.num_weights, cur_bx2);
            let Some((prev_k, prev_bytes)) = (0..cur_k).rev().find_map(|pk| {
                let pb = qtip_packed_bytes(u.num_weights, QTIP_ALLOWED_BITS_X2[pk]);
                (pb < cur_bytes).then_some((pk, pb))
            }) else {
                continue;
            };
            let saved = cur_bytes - prev_bytes;
            let prev_bx2 = QTIP_ALLOWED_BITS_X2[prev_k];
            let d_delta = (u.num_weights as f64)
                * u.sensitivity
                * (2.0_f64.powf(-f64::from(prev_bx2)) - 2.0_f64.powf(-f64::from(cur_bx2)));
            let penalty = d_delta / (saved as f64);
            if best.is_none_or(|(_, _, bp, _)| penalty < bp) {
                best = Some((i, prev_k, penalty, saved));
            }
        }
        let Some((i, prev_k, _, saved)) = best else {
            break;
        };
        idx[i] = prev_k;
        used_bytes_u128 -= u128::from(saved);
    }

    let mut used_bytes = u64::try_from(used_bytes_u128)
        .map_err(|_| WaterFillingError::InvalidInput("allocated bytes exceed u64::MAX"))?;

    // Greedily upgrade steepest marginal distortion reduction that fits within target_bytes.
    loop {
        let mut best: Option<(usize, f64, u64)> = None;
        for (i, u) in units.iter().enumerate() {
            let cur_k = idx[i];
            if cur_k + 1 >= QTIP_ALLOWED_BITS_X2.len() {
                continue;
            }
            let cur_bx2 = QTIP_ALLOWED_BITS_X2[cur_k];
            let next_bx2 = QTIP_ALLOWED_BITS_X2[cur_k + 1];
            let cost = qtip_packed_bytes(u.num_weights, next_bx2)
                - qtip_packed_bytes(u.num_weights, cur_bx2);
            let Some(next_used) = used_bytes.checked_add(cost) else {
                continue;
            };
            if next_used > target_bytes {
                continue;
            }
            let d_gain = (u.num_weights as f64)
                * u.sensitivity
                * (2.0_f64.powf(-f64::from(cur_bx2)) - 2.0_f64.powf(-f64::from(next_bx2)));
            let slope = if cost == 0 {
                f64::INFINITY
            } else {
                d_gain / (cost as f64)
            };
            if best.is_none_or(|(_, bs, _)| slope > bs) {
                best = Some((i, slope, next_used));
            }
        }
        let Some((i, _, next_used)) = best else {
            break;
        };
        idx[i] += 1;
        used_bytes = next_used;
    }

    let expert_bits_x2: Vec<u8> = idx.iter().map(|&k| QTIP_ALLOWED_BITS_X2[k]).collect();
    let mut expert_offsets = Vec::with_capacity(units.len() + 1);
    let mut off = 0u64;
    expert_offsets.push(0);
    let mut total_distortion = 0.0_f64;
    for (u, &bx2) in units.iter().zip(expert_bits_x2.iter()) {
        off = off
            .checked_add(qtip_packed_bytes(u.num_weights, bx2))
            .ok_or(WaterFillingError::InvalidInput("expert offset overflow"))?;
        expert_offsets.push(off);
        total_distortion += (u.num_weights as f64) * u.sensitivity * 2.0_f64.powf(-f64::from(bx2));
    }

    Ok(DiscreteExpertBitPlan {
        expert_bits_x2,
        expert_offsets,
        total_bytes: used_bytes,
        total_distortion,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continuous_water_filling_satisfies_kkt_and_beats_uniform() {
        let units = vec![
            WaterFillingUnit {
                num_weights: 4096,
                sensitivity: 16.0,
            },
            WaterFillingUnit {
                num_weights: 4096,
                sensitivity: 4.0,
            },
            WaterFillingUnit {
                num_weights: 4096,
                sensitivity: 1.0,
            },
            WaterFillingUnit {
                num_weights: 4096,
                sensitivity: 0.25,
            },
        ];
        let target_avg = 3.0;
        let plan = solve_continuous_water_filling(&units, target_avg, 2.0, 5.0).unwrap();

        // Check average rate matches target.
        let avg = plan.bits.iter().sum::<f64>() / (units.len() as f64);
        assert!((avg - target_avg).abs() < 1e-6);

        // KKT condition: λ_i * 2^{-2 b_i*} == μ for all interior variables (2.0 < b_i* < 5.0).
        for (u, &b) in units.iter().zip(plan.bits.iter()) {
            if b > 2.0 + 1e-6 && b < 5.0 - 1e-6 {
                let kkt = u.sensitivity * 2.0_f64.powf(-2.0 * b);
                assert!(
                    (kkt - plan.mu).abs() < 1e-6 * plan.mu,
                    "KKT mismatch: {kkt} vs mu={}",
                    plan.mu
                );
            }
        }

        let uniform_dist: f64 = units
            .iter()
            .map(|u| (u.num_weights as f64) * u.sensitivity * 2.0_f64.powf(-2.0 * target_avg))
            .sum();
        assert!(plan.total_distortion < uniform_dist);
    }

    #[test]
    fn discrete_expert_allocation_respects_budget_and_beats_uniform() {
        let units: Vec<WaterFillingUnit> = (0..8)
            .map(|e| WaterFillingUnit {
                num_weights: 16_384,
                sensitivity: if e < 2 { 10.0 } else { 0.5 },
            })
            .collect();
        // Uniform 3.0 bpw (bits_x2 = 6) = 8 * 6_144 = 49_152 bytes.
        let target_bytes = 49_152u64;
        let plan = allocate_discrete_qtip_bits(&units, target_bytes).unwrap();
        assert!(plan.total_bytes <= target_bytes);
        assert_eq!(plan.expert_offsets.len(), 9);
        assert_eq!(*plan.expert_offsets.last().unwrap(), plan.total_bytes);
        assert!(plan.expert_bits_x2[0] > plan.expert_bits_x2[7]);

        let uniform_dist: f64 = units
            .iter()
            .map(|u| (u.num_weights as f64) * u.sensitivity * 2.0_f64.powf(-6.0))
            .sum();
        assert!(plan.total_distortion < uniform_dist);
    }

    #[test]
    fn discrete_allocation_never_stalls_above_target_or_overflows() {
        // Adjacent rates with identical packed byte counts (w = 3) must downgrade across plateaus.
        let units = vec![
            WaterFillingUnit {
                num_weights: 3,
                sensitivity: 10_000.0,
            },
            WaterFillingUnit {
                num_weights: 3,
                sensitivity: 1.0,
            },
            WaterFillingUnit {
                num_weights: 3,
                sensitivity: 1.0,
            },
            WaterFillingUnit {
                num_weights: 3,
                sensitivity: 1.0,
            },
        ];
        let plan = allocate_discrete_qtip_bits(&units, 4).expect("feasible target=4");
        assert!(plan.total_bytes <= 4, "total_bytes={}", plan.total_bytes);
        assert_eq!(*plan.expert_offsets.last().unwrap(), plan.total_bytes);

        // Overflowing min_bytes (> u64::MAX) must return InfeasibleBudget, not panic or wrap.
        let huge_units: Vec<_> = (0..20)
            .map(|_| WaterFillingUnit {
                num_weights: u64::MAX / 4,
                sensitivity: 100.0,
            })
            .collect();
        assert!(matches!(
            allocate_discrete_qtip_bits(&huge_units, u64::MAX),
            Err(WaterFillingError::InfeasibleBudget { .. })
        ));
    }

    #[test]
    fn continuous_water_filling_handles_extreme_dynamic_range() {
        let units = vec![
            WaterFillingUnit {
                num_weights: 100,
                sensitivity: 1e308,
            },
            WaterFillingUnit {
                num_weights: 100,
                sensitivity: 1.0,
            },
        ];
        let plan = solve_continuous_water_filling(&units, 3.5, 0.0, 5.0).expect("extreme lam_max");
        let avg = plan.bits.iter().sum::<f64>() / 2.0;
        assert!(
            plan.mu.is_finite() && (avg - 3.5).abs() < 1e-6,
            "plan={plan:?}"
        );

        let units2 = vec![
            WaterFillingUnit {
                num_weights: 100,
                sensitivity: 1e20,
            },
            WaterFillingUnit {
                num_weights: 100,
                sensitivity: 1e-20,
            },
        ];
        let plan2 =
            solve_continuous_water_filling(&units2, 4.9, 2.0, 5.0).expect("1e40 dynamic range");
        let avg2 = plan2.bits.iter().sum::<f64>() / 2.0;
        assert!((avg2 - 4.9).abs() < 1e-6, "plan2={plan2:?}");
    }
}
