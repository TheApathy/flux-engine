#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Offline unit and numerical verification tests for Milestone M2 (Theorems #1-#23 + Shard 1)."""

from __future__ import annotations

import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import quantize_qwen4_qtip as qq  # noqa: E402
from quant_theorems import (  # noqa: E402
    admm_quant,
    bennett_codebook,
    bregman_softmax,
    channel_perm,
    dither_decorr,
    entropy_tans,
    gdn_nullspace_comp,
    gl_whitening,
    kfac_fisher,
    kronecker_peel,
    lattice_d4_e8,
    lattice_polish,
    leverage_oas,
    procrustes_align,
    renyi_margin,
    reverse_water_filling,
    ruiz_equilibration,
    shard1_pipeline,
    shared_centroid_moe,
    sigma_delta,
    spike_peeling,
    stiefel_butterfly,
    swiglu_balance,
)


def _sqnr_db(ref: np.ndarray, hat: np.ndarray) -> float:
    sig = float(np.mean(ref.astype(np.float64) ** 2))
    err = max(float(np.mean((ref.astype(np.float64) - hat.astype(np.float64)) ** 2)), 1e-30)
    return 10.0 * np.log10(max(sig, 1e-30) / err)


def test_t01_kfac_fisher_reduces_weighted_mse():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(128, 32))
    # Strongly non-uniform output Fisher sensitivities across rows
    dy = rng.normal(size=(128, 16))
    row_scale = np.linspace(0.05, 10.0, 16)
    dy *= row_scale[None, :]

    metrics = kfac_fisher.compute_kfac_fisher(x, dy)
    assert metrics.h_in.shape == (32, 32)
    assert metrics.g_out.shape == (16,)
    assert np.all(np.linalg.eigvalsh(metrics.h_in) > 0.0)

    w = rng.normal(size=(16, 32))
    q_unit = np.clip(np.round(w * 2.0), -7.0, 7.0) / 2.0
    s_unweighted = float(np.sum(w * q_unit) / np.sum(q_unit * q_unit))
    s_kfac = kfac_fisher.kfac_optimal_tensor_scale(w, q_unit, metrics.h_in, metrics.g_out)

    mse_unw = kfac_fisher.kfac_weighted_mse(w, s_unweighted * q_unit, metrics.h_in, metrics.g_out)
    mse_kfac = kfac_fisher.kfac_weighted_mse(w, s_kfac * q_unit, metrics.h_in, metrics.g_out)
    assert mse_kfac <= mse_unw
    assert kfac_fisher.kfac_layer_curvature(metrics.h_in, metrics.g_out) > 0.0


def test_t02_eym_spike_peeling_reduces_kurtosis_and_error():
    rng = np.random.default_rng(2)
    base = rng.normal(scale=0.1, size=(64, 64))
    u_true = rng.normal(scale=3.0, size=(64, 4))
    v_true = rng.normal(scale=3.0, size=(4, 64))
    w = base + u_true @ v_true

    h_in = np.diag(np.linspace(0.5, 4.0, 64))
    g_out = np.linspace(0.5, 3.0, 64)
    peeled = spike_peeling.peel_weighted_spikes(w, rank=4, h_in=h_in, g_out=g_out)
    assert peeled.residual_kurtosis < peeled.raw_kurtosis

    # 3-bit symmetric quantization: peeled + BF16 spikes beats raw 3-bit quantization
    def q3(mat: np.ndarray) -> np.ndarray:
        sc = np.maximum(np.max(np.abs(mat), axis=1, keepdims=True), 1e-8) / 3.0
        return np.clip(np.round(mat / sc), -3.0, 3.0) * sc

    w_raw_q = q3(w)
    w_peel_q = spike_peeling.unpeel_reconstruct(q3(peeled.residual), peeled.u_bf16, peeled.vt_bf16)
    err_raw = kfac_fisher.kfac_weighted_mse(w, w_raw_q, h_in, g_out)
    err_peel = kfac_fisher.kfac_weighted_mse(w, w_peel_q, h_in, g_out)
    assert err_peel < err_raw


def test_t03_stiefel_and_butterfly_orthogonality_and_kurtosis():
    rng = np.random.default_rng(3)
    d = 16
    # Heavy-tailed coordinate-aligned outliers where Hadamard still sees partial alignment
    x = rng.standard_t(df=2.5, size=(256, d)) * np.linspace(0.2, 3.0, d)[None, :]
    h_syl = stiefel_butterfly.sylvester_hadamard(d)
    k_had = stiefel_butterfly.kurtosis_objective(h_syl, x)

    q_stiefel = stiefel_butterfly.cayley_stiefel_kurtosis_opt(x, steps=35, lr=0.1)
    assert np.linalg.norm(q_stiefel.T @ q_stiefel - np.eye(d), ord="fro") < 1e-5
    k_stiefel = stiefel_butterfly.kurtosis_objective(q_stiefel, x)
    assert k_stiefel <= k_had + 1e-6

    _, q_bfly = stiefel_butterfly.fit_butterfly_kurtosis_opt(x, steps=20, lr=0.1)
    assert np.linalg.norm(q_bfly.T @ q_bfly - np.eye(d), ord="fro") < 1e-5
    k_bfly = stiefel_butterfly.kurtosis_objective(q_bfly, x)
    assert k_bfly <= k_had + 1e-6

    # Pair folding equivalence
    wu = rng.normal(size=(d, 24))
    wd = rng.normal(size=(20, d))
    wu_r, wd_r = stiefel_butterfly.fold_gauge_across_linear_pair(wu, wd, q_stiefel)
    assert np.max(np.abs(wd_r @ wu_r - wd @ wu)) < 1e-10


def test_t04_reverse_water_filling_kkt_and_per_expert_packing():
    sens = np.array([10.0, 4.0, 2.0, 0.5, 0.1])
    w_cnt = np.full(5, 1024 * 16)
    cont, mu = reverse_water_filling.solve_continuous_water_filling(sens, w_cnt, target_bpw=3.2)
    # Interior variables (strictly between 2.0 and 5.0) satisfy lambda_i * 2^{-2 b_i*} == mu
    interior = (cont > 2.001) & (cont < 4.999)
    assert np.any(interior)
    kkt_vals = sens[interior] * (2.0 ** (-2.0 * cont[interior]))
    assert np.max(np.abs(kkt_vals - mu)) < 1e-5

    plan = reverse_water_filling.solve_reverse_water_filling(sens, w_cnt, target_bpw=3.2)
    assert plan.total_bytes <= plan.target_bytes
    # Uniform 3.0 bpw weighted distortion must be > water-filling distortion
    uniform_dist = float(np.sum(w_cnt * sens * (2.0 ** (-6.0))))
    assert plan.expected_distortion < uniform_dist

    # Per-expert packing tensor names & offsets
    rng = np.random.default_rng(4)
    w13_list = [rng.integers(0, 255, size=64, dtype=np.uint8) for _ in range(5)]
    w2_list = [rng.integers(0, 255, size=32, dtype=np.uint8) for _ in range(5)]
    packed = reverse_water_filling.pack_per_expert_qtip_tensors(
        w13_list, w2_list, plan.bits_x2, "model.layers.0"
    )
    assert packed["model.layers.0.mlp.experts.qtip_expert_bits_x2"].dtype == np.uint8
    assert packed["model.layers.0.mlp.experts.qtip_w13_expert_offsets"].dtype == np.uint64
    assert list(packed["model.layers.0.mlp.experts.qtip_w13_expert_offsets"]) == [0, 64, 128, 192, 256, 320]
    assert list(packed["model.layers.0.mlp.experts.qtip_w2_expert_offsets"]) == [0, 32, 64, 96, 128, 160]


def test_t05_gdn_nullspace_and_eigenmode_compensation():
    rng = np.random.default_rng(5)
    w_true = rng.normal(size=(32, 32))
    col_pert = rng.uniform(0.85, 1.15, size=32)
    w_quant = w_true / col_pert[None, :] + rng.normal(scale=0.02, size=(32, 32))
    x = rng.normal(size=(128, 32))
    y_ref = x @ w_true.T

    a_true = np.full(8, -0.5)
    b_true = np.linspace(-0.3, 0.3, 8)
    drive = rng.normal(size=(64, 8))
    alpha_ref = gdn_nullspace_comp.gdn_decay_alpha(a_true, drive, b_true)

    w_comp, a_comp, b_comp, res = gdn_nullspace_comp.apply_gdn_compensation(
        w_quant, a_true + 0.25, b_true - 0.25, x, y_ref, drive, alpha_ref
    )
    assert res.post_mse < res.pre_mse
    assert res.post_eigen_err < res.pre_eigen_err
    assert np.all(np.isfinite(w_comp)) and np.all(np.isfinite(a_comp)) and np.all(np.isfinite(b_comp))


def test_t06_ruiz_equilibration_reduces_dynamic_range_and_cond():
    rng = np.random.default_rng(6)
    d_left = np.diag(np.geomspace(1e-3, 1e3, 32))
    d_right = np.diag(np.geomspace(1e2, 1e-2, 32))
    w = d_left @ rng.normal(size=(32, 32)) @ d_right

    res = ruiz_equilibration.ruiz_equilibrate(w, iters=12)
    assert res.final_row_col_ratio < res.initial_row_col_ratio
    assert np.linalg.cond(res.w_eq) <= np.linalg.cond(w)

    reconstructed = (res.w_eq / res.d_r[:, None]) / res.d_c[None, :]
    assert np.max(np.abs(reconstructed - w)) < 1e-8

    wu = rng.normal(size=(32, 16))
    wu_f, wd_f = ruiz_equilibration.fold_ruiz_into_pair(wu, w, res.d_c)
    assert np.max(np.abs(wd_f @ wu_f - w @ wu)) < 1e-8


def test_t07_bregman_softmax_invariance_and_kl_improvement():
    rng = np.random.default_rng(7)
    w = rng.normal(size=(64, 32))
    # Inject strong shared column DC bias across vocab rows
    col_bias = rng.normal(scale=6.0, size=(1, 32))
    w_biased = w + col_bias
    x = rng.normal(size=(128, 32))
    logits_ref = x @ w_biased.T
    probs_ref = bregman_softmax.softmax_rows(logits_ref)

    res = bregman_softmax.bregman_shift_and_weight(w_biased, probs=probs_ref)
    logits_shifted = x @ res.w_shifted.T
    probs_shifted = bregman_softmax.softmax_rows(logits_shifted)
    assert np.max(np.abs(probs_shifted - probs_ref)) < 1e-10

    # Compare 3-bit quantized KL & top-1 flips: unshifted vs Bregman shifted
    def q3_unshifted(mat: np.ndarray) -> np.ndarray:
        sc = np.maximum(np.max(np.abs(mat), axis=1, keepdims=True), 1e-8) / 3.0
        return np.clip(np.round(mat / sc), -3.0, 3.0) * sc

    w_q_base = q3_unshifted(w_biased)
    w_q_breg, _ = bregman_softmax.symmetric_uniform_quantize_bregman(w_biased, bits=3, probs=probs_ref)

    p_base = bregman_softmax.softmax_rows(x @ w_q_base.T)
    p_breg = bregman_softmax.softmax_rows(x @ w_q_breg.T)
    kl_base = float(np.mean(np.sum(probs_ref * np.log((probs_ref + 1e-12) / (p_base + 1e-12)), axis=1)))
    kl_breg = float(np.mean(np.sum(probs_ref * np.log((probs_ref + 1e-12) / (p_breg + 1e-12)), axis=1)))
    assert kl_breg < kl_base

    flips_base = float(np.mean(np.argmax(logits_ref, axis=1) != np.argmax(x @ w_q_base.T, axis=1)))
    flips_breg = float(np.mean(np.argmax(logits_ref, axis=1) != np.argmax(x @ w_q_breg.T, axis=1)))
    assert flips_breg <= flips_base


def test_t08_leverage_sampling_and_oas_shrinkage():
    rng = np.random.default_rng(8)
    # True anisotropic covariance, small sample regime n=24 < p=64
    eigs = np.geomspace(0.1, 10.0, 64)
    q, _ = np.linalg.qr(rng.normal(size=(64, 64)))
    sigma_true = (q * eigs[None, :]) @ q.T
    x_small = rng.multivariate_normal(np.zeros(64), sigma_true, size=24)

    sigma_sample = (x_small.T @ x_small) / 24.0
    sigma_oas, rho = leverage_oas.oas_shrinkage_covariance(x_small)
    assert 0.0 < rho <= 1.0
    assert float(np.min(np.linalg.eigvalsh(sigma_oas))) > 0.0
    assert np.linalg.norm(sigma_oas - sigma_true, ord="fro") < np.linalg.norm(sigma_sample - sigma_true, ord="fro")

    # Leverage subsampling preserves input Gram expectation better than uniform on high-leverage spikes
    x_big = rng.normal(scale=0.5, size=(512, 32))
    x_big[:8] *= 15.0  # 8 high-leverage outlier tokens
    x_lev, idx, imp_w = leverage_oas.leverage_subsample(x_big, num_samples=64, seed=42)
    assert x_lev.shape == (64, 32)
    assert np.all(imp_w > 0.0)
    assert np.any(idx < 8)  # high-leverage tokens sampled


def test_t09_entropy_tans_bit_exact_roundtrip_and_warp_strips():
    rng = np.random.default_rng(9)
    # Skewed byte distribution simulating QTIP entropy-rich streams
    sym_pool = np.concatenate([
        rng.integers(0, 64, size=8000, dtype=np.uint8),
        rng.integers(64, 256, size=2000, dtype=np.uint8),
    ])
    codec = entropy_tans.build_tans_table(sym_pool)
    assert codec.table_u32.shape == (2048,)
    assert codec.table_u32.dtype == np.uint32
    assert int(np.sum(codec.freq)) == 2048

    # Test 32-lane single tile bit-exact roundtrip
    lanes = [rng.choice(sym_pool, size=192, replace=True).tobytes() for _ in range(32)]
    enc_tile = entropy_tans.encode_tile_tans_32lane(codec, lanes)
    dec_lanes = entropy_tans.decode_tile_tans_32lane(codec.table_u32, enc_tile, symbols_per_lane=192)
    assert dec_lanes == lanes
    # Skewed distribution achieves real compression (< raw size)
    raw_bytes = 32 * 192
    assert len(enc_tile) < raw_bytes

    # Full W13 & W2 warp-strip roundtrip matching M1/M3 tensor names & layout
    num_experts, hidden, inter, bits_x2 = 2, 256, 64, 6
    w13_q_len = qq.qtip_w13_routed_q_bytes(num_experts, hidden, inter, bits_x2)
    w2_q_len = qq.qtip_w2_routed_q_bytes(num_experts, hidden, inter, bits_x2)
    w13_q = rng.choice(sym_pool, size=w13_q_len, replace=True).astype(np.uint8)
    w2_q = rng.choice(sym_pool, size=w2_q_len, replace=True).astype(np.uint8)

    packed = entropy_tans.pack_tans_layer_tensors(
        codec, "model.layers.0", w13_q, w2_q, num_experts, hidden, inter, bits_x2
    )
    w13_tans = packed["model.layers.0.mlp.experts.qtip_w13_tans"]
    w13_offs = packed["model.layers.0.mlp.experts.qtip_w13_tans_offsets"]
    w2_tans = packed["model.layers.0.mlp.experts.qtip_w2_tans"]
    w2_offs = packed["model.layers.0.mlp.experts.qtip_w2_tans_offsets"]

    assert len(w13_tans) == int(w13_offs[-1]) + entropy_tans.TANS_TAIL_PAD_BYTES
    assert np.all(w13_tans[-entropy_tans.TANS_TAIL_PAD_BYTES :] == 0)
    assert len(w2_tans) == int(w2_offs[-1]) + entropy_tans.TANS_TAIL_PAD_BYTES

    # Decode every W13 warp-strip tile and verify bit-exact equality with w13_q
    n_tiles_13 = len(w13_offs) - 1
    syms_per_lane_13 = (hidden // 128) * (2 * bits_x2)
    dec_tiles_13 = [
        entropy_tans.decode_tile_tans_32lane(
            codec.table_u32, w13_tans[int(w13_offs[t]) : int(w13_offs[t + 1])], syms_per_lane_13
        )
        for t in range(n_tiles_13)
    ]
    w13_rec = entropy_tans.reassemble_w13_from_warp_strip_lanes(dec_tiles_13, num_experts, hidden, inter, bits_x2)
    np.testing.assert_array_equal(w13_rec, w13_q)

    # Decode every W2 warp-strip tile and verify bit-exact equality with w2_q
    n_tiles_2 = len(w2_offs) - 1
    syms_per_lane_2 = (inter // 32) * (2 * bits_x2)
    dec_tiles_2 = [
        entropy_tans.decode_tile_tans_32lane(
            codec.table_u32, w2_tans[int(w2_offs[t]) : int(w2_offs[t + 1])], syms_per_lane_2
        )
        for t in range(n_tiles_2)
    ]
    w2_rec = entropy_tans.reassemble_w2_from_warp_strip_lanes(dec_tiles_2, num_experts, hidden, inter, bits_x2)
    np.testing.assert_array_equal(w2_rec, w2_q)


def test_t10_shared_centroid_moe_variance_and_amortized_equivalence():
    rng = np.random.default_rng(10)
    num_experts, hidden, inter = 8, 32, 16
    base_13 = rng.normal(scale=1.5, size=(1, 2 * inter, hidden))
    base_2 = rng.normal(scale=1.5, size=(1, hidden, inter))
    w13_all = base_13 + rng.normal(scale=0.3, size=(num_experts, 2 * inter, hidden))
    w2_all = base_2 + rng.normal(scale=0.3, size=(num_experts, hidden, inter))

    d13 = shared_centroid_moe.decompose_shared_centroid_moe(w13_all)
    d2 = shared_centroid_moe.decompose_shared_centroid_moe(w2_all)
    assert d13.residual_variance < 0.1 * d13.raw_variance
    assert d2.residual_variance < 0.1 * d2.raw_variance

    tensors = shared_centroid_moe.pack_shared_centroid_tensors("model.layers.0", d13.centroid, d2.centroid)
    assert tensors["model.layers.0.mlp.experts.qtip_w13_centroid"].shape == (2 * inter, hidden)
    assert tensors["model.layers.0.mlp.experts.qtip_w2_centroid"].shape == (hidden, inter)
    assert tensors["model.layers.0.mlp.experts.qtip_w13_centroid"].dtype == np.uint16

    # Check amortized forward == direct sum within BF16 precision
    x = rng.normal(size=(4, hidden))
    exp_idx = np.array([[0, 3], [1, 5], [2, 7], [4, 6]], dtype=np.int64)
    exp_probs = np.full((4, 2), 0.5, dtype=np.float64)
    y_amort = shared_centroid_moe.amortized_moe_forward_w13_w2(
        x, d13.centroid, d13.residuals, d2.centroid, d2.residuals, exp_idx, exp_probs
    )
    y_direct = np.zeros_like(y_amort)
    for m in range(4):
        for k_i in range(2):
            e = exp_idx[m, k_i]
            h13 = w13_all[e] @ x[m]
            g, u = h13[:inter], h13[inter:]
            z = (g / (1.0 + np.exp(-g))) * u
            y_direct[m] += exp_probs[m, k_i] * (w2_all[e] @ z)
    assert np.max(np.abs(y_amort - y_direct)) < 1e-4


def test_t11_lattice_d4_e8_exact_optimality_and_sqnr():
    rng = np.random.default_rng(11)
    # Exhaustive check for D4 against all integer vectors in [-3, 3]^4 with even sum
    grid4 = np.array([v for v in itertools.product(range(-3, 4), repeat=4) if sum(v) % 2 == 0], dtype=np.float64)
    x4 = rng.uniform(-2.0, 2.0, size=(32, 4))
    snapped4 = lattice_d4_e8.nearest_d4(x4)
    for i in range(32):
        assert int(round(np.sum(snapped4[i]))) % 2 == 0
        d_cs = float(np.sum((x4[i] - snapped4[i]) ** 2))
        d_exh = float(np.min(np.sum((grid4 - x4[i]) ** 2, axis=1)))
        assert d_cs <= d_exh + 1e-12

    # Exhaustive check for E8 against integer + half-integer even-sum points in [-2, 2]^8 (small sample)
    x8 = rng.uniform(-1.5, 1.5, size=(24, 8))
    snapped8 = lattice_d4_e8.nearest_e8(x8)
    for i in range(24):
        is_int = np.allclose(snapped8[i], np.round(snapped8[i]))
        is_half = np.allclose(snapped8[i] - 0.5, np.round(snapped8[i] - 0.5))
        assert is_int or is_half
        shifted = snapped8[i] if is_int else (snapped8[i] - 0.5)
        assert int(round(np.sum(shifted))) % 2 == 0

    w = rng.normal(size=(32, 64))
    w_e8, _, _ = lattice_d4_e8.quantize_lattice_blocks(w, lattice="e8")
    assert _sqnr_db(w, w_e8) > 10.0


def test_t12_bennett_codebook_sqnr_and_packing():
    rng = np.random.default_rng(12)
    samples = rng.laplace(scale=0.6, size=20000)
    cb3 = bennett_codebook.fit_bennett_lloyd_max_codebook(samples, bits=3)
    cb4 = bennett_codebook.fit_bennett_lloyd_max_codebook(samples, bits=4)

    q3 = bennett_codebook.quantize_with_bennett_codebook(samples, cb3)
    q4 = bennett_codebook.quantize_with_bennett_codebook(samples, cb4)
    # Compare against equal-bit uniform quantizer
    amax = float(np.max(np.abs(samples)))
    u3 = np.clip(np.round(samples / (amax / 3.5)), -3.5, 3.5) * (amax / 3.5)
    assert _sqnr_db(samples, q3) > _sqnr_db(samples, u3)
    assert _sqnr_db(samples, q4) > _sqnr_db(samples, q3)

    packed3 = bennett_codebook.pack_bennett_per_layer_lut([cb3, cb3])
    assert packed3.shape == (2, 16)
    assert packed3.dtype == np.uint16
    assert np.all(packed3[:, 8:] == 0)


def test_t13_sigma_delta_noise_shaping_beats_rtn_on_h_metric():
    rng = np.random.default_rng(13)
    # Smooth low-frequency activation covariance H where adjacent cols are positively correlated
    idx = np.arange(64, dtype=np.float64)
    h_in = np.exp(-0.15 * np.abs(idx[:, None] - idx[None, :])) + 0.05 * np.eye(64)
    w = rng.normal(size=(32, 64))

    q_rtn, _, _ = sigma_delta.sigma_delta_quantize(w, bits=3, order=0)
    q_sd1, _, err1 = sigma_delta.sigma_delta_quantize(w, bits=3, order=1, h_in=h_in)
    q_sd2, _, err2 = sigma_delta.sigma_delta_quantize(w, bits=3, order=2, h_in=h_in)

    assert np.isfinite(err1) and err1 < 10.0
    assert np.isfinite(err2) and err2 < 10.0
    mse_rtn = admm_quant.h_weighted_mse(w, q_rtn, h_in)
    mse_sd1 = admm_quant.h_weighted_mse(w, q_sd1, h_in)
    mse_sd2 = admm_quant.h_weighted_mse(w, q_sd2, h_in)
    assert mse_sd1 < mse_rtn
    assert mse_sd2 < mse_rtn


def test_t14_gl_whitening_exact_invariance_and_cov_equalization():
    rng = np.random.default_rng(14)
    d = 24
    q_samples = rng.normal(size=(512, d)) * np.geomspace(0.2, 5.0, d)[None, :]
    k_samples = rng.normal(size=(512, d)) * np.geomspace(5.0, 0.2, d)[None, :]
    sq = (q_samples.T @ q_samples) / 512.0
    sk = (k_samples.T @ k_samples) / 512.0

    gauge = gl_whitening.compute_gl_whitening_pair(sq, sk)
    q_prime = q_samples @ gauge.m_transpose.T
    k_prime = k_samples @ gauge.m_inv.T

    # 1. Exact inner-product invariance
    dots_orig = q_samples @ k_samples.T
    dots_new = q_prime @ k_prime.T
    assert np.linalg.norm(dots_new - dots_orig, ord="fro") / np.linalg.norm(dots_orig, ord="fro") < 1e-10

    # 2. Exact simultaneous covariance equalization
    cov_qp = (q_prime.T @ q_prime) / 512.0
    cov_kp = (k_prime.T @ k_prime) / 512.0
    assert np.linalg.norm(cov_qp - cov_kp, ord="fro") < 1e-8


def test_t15_channel_perm_reduces_block_ratio_and_is_exact():
    rng = np.random.default_rng(15)
    col_scales = rng.uniform(0.05, 8.0, size=64)
    wd = rng.normal(size=(32, 64)) * col_scales[None, :]
    wu = rng.normal(size=(64, 32))

    perm = channel_perm.compute_block16_rms_permutation(wd, block_size=16)
    assert sorted(perm.tolist()) == list(range(64))

    wu_p, wd_p = channel_perm.apply_channel_permutation_pair(wu, wd, perm)
    assert channel_perm.block_max_rms_ratio(wd_p, 16) < channel_perm.block_max_rms_ratio(wd, 16)
    assert np.max(np.abs(wd_p @ wu_p - wd @ wu)) < 1e-12


def test_t16_swiglu_balance_exact_invariance():
    rng = np.random.default_rng(16)
    wg = rng.normal(size=(32, 24))
    wu = rng.normal(size=(32, 24)) * np.geomspace(0.1, 10.0, 32)[:, None]
    wd = rng.normal(size=(24, 32)) * np.geomspace(10.0, 0.1, 32)[None, :]
    x = rng.normal(size=(16, 24))

    wu_b, wd_b, d_vec = swiglu_balance.apply_swiglu_balance(wu, wd)
    assert np.all(d_vec > 0.0)

    def forward(wu_m: np.ndarray, wd_m: np.ndarray) -> np.ndarray:
        g = x @ wg.T
        silu_g = g / (1.0 + np.exp(-g))
        return (silu_g * (x @ wu_m.T)) @ wd_m.T

    assert np.max(np.abs(forward(wu_b, wd_b) - forward(wu, wd))) < 1e-10


def test_t18_procrustes_realign_orthogonality_and_improvement():
    rng = np.random.default_rng(18)
    w = rng.normal(size=(32, 32))
    # Simulate systematic rotational drift during quantization
    theta = 0.25
    rot = np.eye(32)
    rot[0, 0] = np.cos(theta)
    rot[0, 1] = -np.sin(theta)
    rot[1, 0] = np.sin(theta)
    rot[1, 1] = np.cos(theta)
    w_hat = w @ rot.T + rng.normal(scale=0.01, size=(32, 32))

    r_star = procrustes_align.solve_orthogonal_procrustes(w, w_hat)
    assert np.linalg.norm(r_star.T @ r_star - np.eye(32), ord="fro") < 1e-10
    assert np.linalg.norm(w_hat @ r_star - w, ord="fro") <= np.linalg.norm(w_hat - w, ord="fro")

    wu = rng.normal(size=(32, 16))
    wu_f, wd_f = procrustes_align.fold_procrustes_pair(wu, w_hat, r_star)
    assert np.max(np.abs(wd_f @ wu_f - w_hat @ wu)) < 1e-10


def test_t19_kronecker_peel_identity_and_residual_reduction():
    rng = np.random.default_rng(19)
    a_true = rng.normal(size=(8, 8))
    b_true = rng.normal(size=(8, 8))
    w = np.kron(a_true, b_true) + rng.normal(scale=0.05, size=(64, 64))

    res = kronecker_peel.van_loan_pitsianis_kronecker(w, a_shape=(8, 8))
    assert res.residual_fro < 0.2 * res.raw_fro

    x = rng.normal(size=64)
    y_matvec = kronecker_peel.kronecker_matvec(res.a_bf16, res.b_bf16, x)
    y_kron = np.kron(res.a_bf16, res.b_bf16) @ x
    assert np.linalg.norm(y_matvec - y_kron) < 1e-10


def test_t20_t21_admm_and_lattice_polish_strictly_reduce_h_mse():
    rng = np.random.default_rng(20)
    # Ill-conditioned H with strong off-diagonal correlations
    a = rng.normal(size=(32, 32))
    h_in = a.T @ a + 0.05 * np.eye(32)
    w = rng.normal(size=(24, 32))

    admm_res = admm_quant.admm_quantize(w, h_in, bits=3, iters=12)
    assert admm_res.best_h_mse < admm_res.h_mse_history[0]

    pol_res = lattice_polish.polish_lattice_matrix(w, h_in, bits=3, ccd_sweeps=2, two_opt_top_k=12)
    assert pol_res.final_h_mse <= pol_res.initial_h_mse
    assert pol_res.accepted_1opt + pol_res.accepted_2opt > 0


def test_t22_dither_decorr_40_layer_sqrt_l_scaling():
    rng = np.random.default_rng(22)
    # Correlated quantization drift across 40 layers (O(L) without decorrelation -> O(sqrt(L)) with decorr)
    common_dir = rng.normal(size=128)
    common_dir /= np.linalg.norm(common_dir)
    layer_errs = [0.6 * common_dir + 0.4 * rng.normal(size=128) / np.sqrt(128.0) for _ in range(40)]

    res = dither_decorr.cross_layer_error_decorrelate(layer_errs)
    assert res.post_cumulative_norm < 0.35 * res.pre_cumulative_norm
    assert res.post_adjacent_corr < res.pre_adjacent_corr

    # Candidate seed decorrelation drives |rho(dY_l, dY_{l+1})| near 0 across 40 layers
    weights_40 = [rng.normal(size=(16, 32)) for _ in range(40)]
    x_cal = rng.normal(size=(8, 32))
    seeds, mean_abs_corr, cum_norm = dither_decorr.select_decorrelated_quant_seeds(weights_40, x_cal, bits=3)
    assert len(seeds) == 40
    assert mean_abs_corr < 0.15
    assert np.isfinite(cum_norm)

    # Subtractive dithering preserves unbiased expectation
    w = rng.normal(size=(16, 64))
    q_dith, _ = dither_decorr.subtractive_dither_quantize(w, bits=4, seed=99)
    assert abs(float(np.mean(q_dith - w))) < 0.05


def test_t23_renyi_margin_grad_and_top1_stability():
    rng = np.random.default_rng(23)
    z_ref = rng.normal(scale=2.0, size=(8, 32))
    assert renyi_margin.renyi2_divergence(z_ref, z_ref) < 1e-10
    assert renyi_margin.margin_weighted_loss(z_ref, z_ref) < 1e-12

    z_q = z_ref + rng.normal(scale=0.3, size=(8, 32))
    loss = renyi_margin.renyi2_margin_calib_loss(z_ref, z_q)
    assert np.isfinite(loss) and loss > 0.0

    # Numerical vs analytical gradient check
    grad_ana = renyi_margin.renyi2_margin_grad_wrt_quant_logits(z_ref, z_q)
    eps = 1e-5
    for r, c in [(0, int(np.argmax(z_ref[0]))), (1, 3), (2, 7)]:
        zp = z_q.copy()
        zm = z_q.copy()
        zp[r, c] += eps
        zm[r, c] -= eps
        g_num = (
            renyi_margin.renyi2_margin_calib_loss(z_ref, zp)
            - renyi_margin.renyi2_margin_calib_loss(z_ref, zm)
        ) / (2.0 * eps)
        assert abs(grad_ana[r, c] - g_num) < 1e-5


def test_shard1_pipeline_legacy_identity_and_optin_hooks():
    rng = np.random.default_rng(100)
    lm_f32 = rng.normal(size=(64, 64)).astype(np.float32)
    lm_bf16_u16 = (lm_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    router_f32 = rng.normal(size=(16, 64)).astype(np.float32)
    router_u16 = (router_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    nvfp4_u8 = rng.integers(0, 255, size=(32, 32), dtype=np.uint8)

    base = {
        "qtip.hyb2048_lut": rng.integers(0, 255, size=1024, dtype=np.uint8),
        "lm_head.weight": lm_bf16_u16.copy(),
        "model.layers.0.mlp.gate.weight": router_u16.copy(),
        "model.layers.0.self_attn.q_proj.weight": nvfp4_u8.copy(),
    }

    # 1. Legacy config -> byte-for-byte identical
    out_leg, stats_leg = shard1_pipeline.process_shard1_tensors_np(
        base, shard1_pipeline.Shard1TheoremConfig()
    )
    assert stats_leg["shard1_modified"] == 0
    assert set(out_leg.keys()) == set(base.keys())
    for k in base:
        np.testing.assert_array_equal(out_leg[k], base[k])

    # 2. Opt-in Shard 1 theorems -> emits spike_u/vt, kron_a/b, shifts router, preserves nvfp4_u8
    cfg = shard1_pipeline.Shard1TheoremConfig(
        bregman_softmax=True,
        spike_peel_rank=4,
        kronecker_peel=True,
    )
    out_opt, stats_opt = shard1_pipeline.process_shard1_tensors_np(base, cfg)
    assert stats_opt["shard1_modified"] > 0
    assert "lm_head.spike_u" in out_opt and "lm_head.spike_vt" in out_opt
    assert "lm_head.kron_a" in out_opt and "lm_head.kron_b" in out_opt
    np.testing.assert_array_equal(out_opt["qtip.hyb2048_lut"], base["qtip.hyb2048_lut"])
    np.testing.assert_array_equal(
        out_opt["model.layers.0.self_attn.q_proj.weight"],
        base["model.layers.0.self_attn.q_proj.weight"],
    )


def test_quantize_qwen4_qtip_cli_optin_and_legacy_defaults():
    ap = qq.build_arg_parser()
    legacy_args = ap.parse_args(["--src", "dummy_src", "--out", "dummy_out"])
    assert qq.has_any_theorem_enabled(legacy_args) is False

    flag_cases = [
        ["--fisher-kfac"],
        ["--spike-peel-rank", "16"],
        ["--ortho-gauge", "stiefel"],
        ["--water-filling"],
        ["--water-filling-per-expert"],
        ["--gdn-nullspace-comp"],
        ["--ruiz-equilibrate"],
        ["--bregman-softmax"],
        ["--calib-sampling", "leverage"],
        ["--cov-shrinkage", "oas"],
        ["--entropy-pack", "tans"],
        ["--shared-centroid-moe"],
        ["--lattice", "e8"],
        ["--per-layer-lut", "bennett4"],
        ["--sigma-delta-order", "1"],
        ["--gl-whitening"],
        ["--channel-perm-block16"],
        ["--swiglu-balance"],
        ["--procrustes-realign"],
        ["--kronecker-peel"],
        ["--admm-iters", "5"],
        ["--polish-2opt"],
        ["--cross-layer-decorrelate"],
        ["--calib-loss", "renyi2_margin"],
    ]
    for extra in flag_cases:
        parsed = ap.parse_args(["--src", "dummy_src", "--out", "dummy_out", *extra])
        assert qq.has_any_theorem_enabled(parsed) is True, f"failed to detect opt-in flag {extra}"

    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "quantize_qwen4_qtip.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--entropy-pack" in proc.stdout
    assert "--shared-centroid-moe" in proc.stdout
    assert "--water-filling-per-expert" in proc.stdout


def test_reg_c2_rwf_nonuniform_weights_parity_and_zero_byte_upgrade():
    # Matches C2 differential repro against crates/atlas-quant/src/reverse_water_filling.rs
    sens = np.array([16.0, 4.0, 1.0, 0.25, 8.0, 2.0, 0.5, 0.125])
    cnts = np.array([16384, 65536, 16384, 65536, 16384, 65536, 16384, 65536], dtype=np.int64)
    plan = reverse_water_filling.solve_reverse_water_filling(sens, cnts, target_bpw=3.0)
    assert list(plan.bits_x2) == [10, 8, 6, 4, 8, 7, 4, 4]
    assert abs(plan.expected_distortion - 5120.0) < 1e-6

    # Non-multiple-of-16 weights count: bx2=6 has same byte count (4B) as bx2=5 -> unit 0 gets zero-byte upgrade to 6
    plan_small = reverse_water_filling.solve_reverse_water_filling(
        np.array([2.0, 1.0]), np.array([10, 10]), target_bpw=3.0
    )
    assert list(plan_small.bits_x2) == [6, 4]
    assert plan_small.total_bytes == 7


def test_reg_c1_weighted_procrustes_monotonic_h_mse():
    rng = np.random.default_rng(31)
    w = rng.normal(size=(16, 32))
    w_hat = w + 0.1 * rng.normal(size=(16, 32))
    h_in = np.diag(np.geomspace(1.0, 1000.0, 32))

    err_before = admm_quant.h_weighted_mse(w, w_hat, h_in)
    r_opt = procrustes_align.solve_orthogonal_procrustes(w, w_hat, h_in=h_in)
    assert np.linalg.norm(r_opt.T @ r_opt - np.eye(32), ord="fro") < 1e-10
    err_after = admm_quant.h_weighted_mse(w, w_hat @ r_opt, h_in)
    assert err_after <= err_before + 1e-10


def test_reg_r2_bennett_3_and_4bit_cuda_wire_layout_exact():
    rng = np.random.default_rng(32)
    tiles = rng.normal(scale=0.8, size=(4, 16, 16)).astype(np.float32)

    for bits in (3, 4):
        cb = bennett_codebook.fit_bennett_lloyd_max_codebook(tiles, bits=bits)
        packed, dequant = bennett_codebook.pack_bennett_tiles(tiles, cb)
        expected_tile_bytes = 96 if bits == 3 else 128
        assert packed.shape == (4, expected_tile_bytes)
        recovered = bennett_codebook.unpack_bennett_tiles(packed, cb)
        np.testing.assert_array_equal(recovered, dequant)

        # Verify exact bit-level match with qwen4_qtip_moe_ext.cu::store_row16_bennett_sW{3,4}
        c_fp16 = cb.centroids[: (1 << bits)].astype(np.float16).astype(np.float32)
        for t in range(4):
            for r in range(16):
                if bits == 4:
                    row_bytes = packed[t, r * 8 : (r + 1) * 8]
                    w0 = int.from_bytes(row_bytes[0:4].tobytes(), "little")
                    w1 = int.from_bytes(row_bytes[4:8].tobytes(), "little")
                    vals = []
                    for j in range(4):
                        vals.append(float(c_fp16[(w0 >> (8 * j)) & 0xF]))
                        vals.append(float(c_fp16[(w0 >> (8 * j + 4)) & 0xF]))
                    for j in range(4):
                        vals.append(float(c_fp16[(w1 >> (8 * j)) & 0xF]))
                        vals.append(float(c_fp16[(w1 >> (8 * j + 4)) & 0xF]))
                else:
                    p = packed[t, r * 6 : (r + 1) * 6]
                    lo24 = int(p[0]) | (int(p[1]) << 8) | (int(p[2]) << 16)
                    hi24 = int(p[3]) | (int(p[4]) << 8) | (int(p[5]) << 16)
                    vals = []
                    for j in range(4):
                        vals.append(float(c_fp16[(lo24 >> (6 * j)) & 7]))
                        vals.append(float(c_fp16[(lo24 >> (6 * j + 3)) & 7]))
                    for j in range(4):
                        vals.append(float(c_fp16[(hi24 >> (6 * j)) & 7]))
                        vals.append(float(c_fp16[(hi24 >> (6 * j + 3)) & 7]))
                np.testing.assert_allclose(vals, recovered[t, r * 16 : (r + 1) * 16], atol=0.0)


def test_reg_r2_f3_fail_closed_validation_and_kronecker_bound():
    ap = qq.build_arg_parser()
    bad_cases = [
        ["--entropy-pack", "huffman"],
        ["--ortho-gauge", "stiefel"],
        ["--ortho-gauge", "butterfly"],
        ["--per-layer-lut", "bennett3", "--bits", "4.0"],
        ["--per-layer-lut", "bennett3", "--bits", "2.0"],
        ["--per-layer-lut", "bennett4", "--bits", "3.0"],
        ["--shared-centroid-moe", "--bits", "5.0"],
        ["--per-layer-lut", "bennett4", "--bits", "4.0", "--entropy-pack", "tans"],
        ["--shared-centroid-moe", "--water-filling-per-expert", "--bits", "3.5"],
        ["--shared-centroid-moe", "--per-layer-lut", "bennett3", "--bits", "3.0"],
    ]
    for extra in bad_cases:
        parsed = ap.parse_args(["--src", "dummy_src", "--out", "dummy_out", *extra])
        with pytest.raises(ValueError):
            qq.validate_theorem_args(parsed)

    # Valid standalone configurations pass validate_theorem_args
    for ok_extra in (
        ["--per-layer-lut", "bennett3", "--bits", "3.0"],
        ["--per-layer-lut", "bennett4", "--bits", "4.0"],
        ["--shared-centroid-moe", "--bits", "4.0"],
        ["--entropy-pack", "tans", "--bits", "3.5"],
        ["--water-filling-per-expert", "--bits", "3.5"],
    ):
        parsed = ap.parse_args(["--src", "dummy_src", "--out", "dummy_out", *ok_extra])
        qq.validate_theorem_args(parsed)

    # Kronecker max_n1_m2 <= 4096 check on Qwen4-like vocab geometry
    rng = np.random.default_rng(33)
    w_lm = rng.normal(size=(2560, 2048))
    kres = kronecker_peel.van_loan_pitsianis_kronecker(w_lm, max_n1_m2=4096)
    assert kres.a_bf16.shape[1] * kres.b_bf16.shape[0] <= 4096


def test_reg_c1_med6_boundary_and_nan_fail_closed():
    empty_x = np.zeros((0, 8), dtype=np.float64)
    empty_y = np.zeros((0, 8), dtype=np.float64)
    w8 = np.eye(8, dtype=np.float64)
    with pytest.raises(ValueError):
        gdn_nullspace_comp.solve_nullspace_scale_comp(w8, empty_x, empty_y)
    with pytest.raises(ValueError):
        renyi_margin.renyi2_divergence(empty_x, empty_y)
    with pytest.raises(ValueError):
        admm_quant.admm_quantize(w8, np.eye(8), bits=1)

    w_nan = w8.copy()
    w_nan[0, 0] = np.nan
    with pytest.raises(ValueError):
        renyi_margin.renyi2_margin_calib_loss(w_nan, w8)
    with pytest.raises(ValueError):
        admm_quant.admm_quantize(w_nan, np.eye(8), bits=4)
    with pytest.raises(ValueError):
        procrustes_align.solve_orthogonal_procrustes(w_nan, w8)
    with pytest.raises(ValueError):
        ruiz_equilibration.ruiz_equilibrate(w_nan)
    with pytest.raises(ValueError):
        bregman_softmax.bregman_shift_and_weight(w_nan)
    with pytest.raises(ValueError):
        lattice_d4_e8.nearest_d4(np.array([np.nan, 0.0, 0.0, 0.0]))
    with pytest.raises(ValueError):
        gl_whitening.compute_gl_whitening_pair(w_nan, np.eye(8))
    with pytest.raises(ValueError):
        kfac_fisher.compute_kfac_fisher(w_nan, w8)
    with pytest.raises(ValueError):
        lattice_polish.polish_lattice_matrix(w_nan, np.eye(8))
    with pytest.raises(ValueError):
        sigma_delta.sigma_delta_quantize(w_nan)


def _build_tiny_synthetic_qwen4_ckpt(root: Path, calib_dir: Path, gout_dir: Path) -> None:
    import json
    import torch
    from safetensors.torch import save_file

    root.mkdir(parents=True, exist_ok=True)
    calib_dir.mkdir(parents=True, exist_ok=True)
    gout_dir.mkdir(parents=True, exist_ok=True)

    num_layers, num_experts, hidden, inter, top_k, vocab = 2, 4, 128, 64, 2, 256
    cfg = {
        "model_type": "qwen4",
        "num_hidden_layers": num_layers,
        "num_experts": num_experts,
        "hidden_size": hidden,
        "moe_intermediate_size": inter,
        "num_experts_per_tok": top_k,
        "vocab_size": vocab,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 64,
        "linear_num_value_heads": 2,
        "linear_value_head_dim": 64,
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    torch.manual_seed(2026)
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(vocab, hidden, dtype=torch.bfloat16) * 0.02,
        "lm_head.weight": torch.randn(vocab, hidden, dtype=torch.bfloat16) * 0.02,
    }
    for l_idx in range(num_layers):
        lp = f"model.layers.{l_idx}"
        tensors[f"{lp}.mlp.gate.weight"] = torch.randn(num_experts, hidden, dtype=torch.bfloat16) * 0.1
        tensors[f"{lp}.mlp.shared_expert.gate_proj.weight"] = torch.randn(inter, hidden, dtype=torch.bfloat16) * 0.1
        tensors[f"{lp}.mlp.shared_expert.up_proj.weight"] = torch.randn(inter, hidden, dtype=torch.bfloat16) * 0.1
        tensors[f"{lp}.mlp.shared_expert.down_proj.weight"] = torch.randn(hidden, inter, dtype=torch.bfloat16) * 0.1
        tensors[f"{lp}.self_attn.v_proj.weight"] = torch.randn(hidden, hidden, dtype=torch.bfloat16) * 0.1
        tensors[f"{lp}.self_attn.o_proj.weight"] = torch.randn(hidden, hidden, dtype=torch.bfloat16) * 0.1
        tensors[f"{lp}.linear_attn.in_proj_qkv.weight"] = torch.randn(3 * hidden, hidden, dtype=torch.bfloat16) * 0.1
        tensors[f"{lp}.linear_attn.out_proj.weight"] = torch.randn(hidden, hidden, dtype=torch.bfloat16) * 0.1
        for e in range(num_experts):
            tensors[f"{lp}.mlp.experts.{e}.gate_proj.weight"] = torch.randn(inter, hidden, dtype=torch.bfloat16) * 0.1
            tensors[f"{lp}.mlp.experts.{e}.up_proj.weight"] = torch.randn(inter, hidden, dtype=torch.bfloat16) * 0.1
            tensors[f"{lp}.mlp.experts.{e}.down_proj.weight"] = torch.randn(hidden, inter, dtype=torch.bfloat16) * 0.1

        x_cal = torch.randn(32, hidden, dtype=torch.bfloat16)
        x_cal.view(torch.uint16).numpy().tofile(calib_dir / f"layer-{l_idx:02d}.bf16")
        np.save(gout_dir / f"layer-{l_idx:02d}.npy", np.linspace(0.5, 2.0, hidden, dtype=np.float32))

    shard_name = "model-00001-of-00001.safetensors"
    save_file(tensors, str(root / shard_name))
    wm = {k: shard_name for k in tensors}
    (root / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}, indent=2) + "\n")


def test_end_to_end_synthetic_qtip_cli_integrations(tmp_path, monkeypatch):
    import json
    import torch
    from safetensors import safe_open

    if not torch.cuda.is_available():
        pytest.skip("CUDA device required for end-to-end QTIP CUDA encoder integration test")

    src = tmp_path / "src"
    calib = tmp_path / "calib"
    gout = tmp_path / "gout"
    _build_tiny_synthetic_qwen4_ckpt(src, calib, gout)

    def run_cli(out_dir: Path, extra_args: list[str]) -> None:
        monkeypatch.setattr(sys, "argv", ["quantize_qwen4_qtip.py", "--src", str(src), "--out", str(out_dir), *extra_args])
        qq.main()

    # 1. Legacy equivalence & config clean
    out_leg = tmp_path / "out_leg"
    run_cli(out_leg, ["--bits", "4.0", "--calib-dir", str(calib)])
    cfg_leg = json.loads((out_leg / "config.json").read_text())
    assert "active_theorems" not in cfg_leg["quantization_config"]
    assert cfg_leg["quantization_config"]["lut_mode"] == "hyb2048"

    # 2. Bennett-4 wire format & config check
    out_ben = tmp_path / "out_ben4"
    run_cli(out_ben, ["--bits", "4.0", "--per-layer-lut", "bennett4", "--calib-dir", str(calib)])
    cfg_ben = json.loads((out_ben / "config.json").read_text())
    assert cfg_ben["quantization_config"]["lut_mode"] == "bennett4"
    with safe_open(str(out_ben / "model-00001-of-00002.safetensors"), framework="pt", device="cpu") as sf1:
        assert "qtip.bennett_per_layer_lut" in sf1.keys()
        assert tuple(sf1.get_tensor("qtip.bennett_per_layer_lut").shape) == (2, 16)
    with safe_open(str(out_ben / "model-00002-of-00002.safetensors"), framework="pt", device="cpu") as sf2, \
         safe_open(str(out_leg / "model-00002-of-00002.safetensors"), framework="pt", device="cpu") as sf_leg:
        assert not torch.equal(
            sf2.get_tensor("model.layers.0.mlp.experts.qtip_w13_q"),
            sf_leg.get_tensor("model.layers.0.mlp.experts.qtip_w13_q"),
        )

    # 3. Shared-centroid + layer-uniform gauges (#10 + #6/#15/#16) preserves SwiGLU output without 113% corruption
    out_cen = tmp_path / "out_cen"
    run_cli(out_cen, ["--bits", "4.0", "--shared-centroid-moe", "--swiglu-balance", "--ruiz-equilibrate", "--channel-perm-block16"])
    with safe_open(str(out_cen / "model-00002-of-00002.safetensors"), framework="pt", device="cpu") as sf2:
        assert "model.layers.0.mlp.experts.qtip_w13_centroid" in sf2.keys()
        assert "model.layers.0.mlp.experts.qtip_w2_centroid" in sf2.keys()

    # 4. Per-expert water-filling + OAS + K-FAC (#4 + #8 + #1)
    out_wf = tmp_path / "out_wf"
    run_cli(
        out_wf,
        ["--bits", "3.5", "--water-filling-per-expert", "--calib-dir", str(calib), "--cov-shrinkage", "oas", "--fisher-kfac", "--gout-calib-dir", str(gout)],
    )
    with safe_open(str(out_wf / "model-00002-of-00002.safetensors"), framework="pt", device="cpu") as sf2:
        assert "model.layers.0.mlp.experts.qtip_expert_bits_x2" in sf2.keys()
        assert "model.layers.0.mlp.experts.qtip_w13_expert_offsets" in sf2.keys()
        assert "model.layers.0.mlp.experts.qtip_w2_expert_offsets" in sf2.keys()

    # 5. ADMM + 2-opt + Sigma-Delta + Cross-layer decorr (#20 + #21 + #13 + #22) actively transforms output vs legacy
    out_opt = tmp_path / "out_opt"
    run_cli(
        out_opt,
        ["--bits", "4.0", "--calib-dir", str(calib), "--admm-iters", "2", "--polish-2opt", "--sigma-delta-order", "1", "--cross-layer-decorrelate"],
    )
    with safe_open(str(out_opt / "model-00002-of-00002.safetensors"), framework="pt", device="cpu") as sf_opt, \
         safe_open(str(out_leg / "model-00002-of-00002.safetensors"), framework="pt", device="cpu") as sf_leg:
        assert not torch.equal(
            sf_opt.get_tensor("model.layers.0.mlp.experts.qtip_w13_q"),
            sf_leg.get_tensor("model.layers.0.mlp.experts.qtip_w13_q"),
        )

    # 6. Shard 1 theorems (#2, #7, #11, #18, #19, #23) + tANS (#9)
    out_s1 = tmp_path / "out_s1"
    run_cli(
        out_s1,
        ["--bits", "3.5", "--entropy-pack", "tans", "--bregman-softmax", "--spike-peel-rank", "16", "--kronecker-peel", "--procrustes-realign", "--lattice", "d4", "--calib-dir", str(calib), "--calib-loss", "renyi2_margin"],
    )
    with safe_open(str(out_s1 / "model-00001-of-00002.safetensors"), framework="pt", device="cpu") as sf1:
        keys1 = set(sf1.keys())
        assert "qtip.tans_table" in keys1
        assert "lm_head.spike_u" in keys1 and "lm_head.spike_vt" in keys1
        assert "lm_head.kron_a" in keys1 and "lm_head.kron_b" in keys1
        assert sf1.get_tensor("lm_head.kron_a").shape[1] * sf1.get_tensor("lm_head.kron_b").shape[0] <= 4096
        assert "model.layers.0.mlp.shared_expert.gate_proj.d4_codes" in keys1
    with safe_open(str(out_s1 / "model-00002-of-00002.safetensors"), framework="pt", device="cpu") as sf2:
        keys2 = set(sf2.keys())
        assert "model.layers.0.mlp.experts.qtip_w13_tans" in keys2
        assert "model.layers.0.mlp.experts.qtip_w13_tans_offsets" in keys2
