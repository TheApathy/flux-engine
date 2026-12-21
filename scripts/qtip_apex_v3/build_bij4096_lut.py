#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""
Bijective Zero-Collision 4096-Point 2D Gaussian LUT Generator (`qtip_lut4096_f16.bin`)
for `QTIP-APEX-V3` (`B = 1..7`, 16,384 bytes = 4096 x 2 x float16 little-endian).

Replaces V2's hash-expanded `qtip_lut256_f16.bin` (which lost 57% of states to birthday
collisions -> only 1,765/4,096 unique pairs, kurtosis 3.479, CB_RMS 1.1187) with a
strictly bijective, zero-collision, isotropic 2D Gaussian codebook:
  - 4,096 / 4,096 strictly unique FP16 (x, y) pairs
  - Exact zero mean (|mean| < 1e-4)
  - Exact unit RMS (rms = 1.0000 after FP16 rounding)
  - Gaussian kurtosis ~ 3.00
  - Optimal state-to-point permutation across 12-bit trellis transitions
"""

import argparse
import ctypes
import math
import os
from pathlib import Path

import numpy as np

WORK_DIR = Path(os.environ.get("QTIP_APEX_WORK_DIR", "/tmp/dsv41_apex"))
DEFAULT_OUT = WORK_DIR / "qtip_lut4096_f16.bin"
DEFAULT_SO = WORK_DIR / "libqtip_apex_v3_enc.so"
PHI_INV = (math.sqrt(5.0) - 1.0) * 0.5  # 0.6180339887498949


def cond_exp_chi2_radii(n_shells: int) -> np.ndarray:
    """
    Exact conditional-RMS radii r_i = sqrt(E[R^2 | R^2 in [q_i, q_{i+1}]]) for R^2 ~ Exp(1/2).
    Satisfies mean(r_i^2) == 2.000000 exactly!
    """
    i = np.arange(n_shells, dtype=np.float64)
    u0 = i / n_shells
    u1 = (i + 1.0) / n_shells
    s0 = 1.0 - u0  # exp(-q0/2)
    s1 = 1.0 - u1  # exp(-q1/2)
    q0 = -2.0 * np.log(s0)
    # Handle last shell where u1 == 1.0 (s1 == 0, q1 * s1 -> 0)
    q1_s1 = np.where(s1 > 0.0, (-2.0 * np.log(np.maximum(s1, 1e-300))) * s1, 0.0)
    er2 = 2.0 + (q0 * s0 - q1_s1) / (s0 - s1)
    return np.sqrt(er2)


def make_points_polar_1024x4() -> np.ndarray:
    """
    1024 exact conditional-RMS chi(2) radial shells x 4-fold exact 90-deg symmetry
    with golden-angle offset per shell.
    Returns [4096, 2] float64 ordered as [shell_idx (0..1023), quad (0..3)] -> idx = shell*4 + quad.
    Properties: exact zero mean, exact zero covariance, exact isotropy, kurt ~ 3.000.
    """
    radii = cond_exp_chi2_radii(1024)
    pts = np.empty((1024, 4, 2), dtype=np.float64)
    for i in range(1024):
        base_theta = 2.0 * math.pi * ((i * PHI_INV) % 1.0)
        r = radii[i]
        c = r * math.cos(base_theta)
        s = r * math.sin(base_theta)
        # 4-fold exact rotation: 0, +90, +180, +270 deg
        pts[i, 0] = (c, s)
        pts[i, 1] = (-s, c)
        pts[i, 2] = (-c, -s)
        pts[i, 3] = (s, -c)
    return pts.reshape(4096, 2)


def make_points_polar_64x64() -> np.ndarray:
    """
    64 exact conditional-RMS chi(2) radial shells x 64 uniform angles per shell
    with golden-angle phase offset per shell.
    Returns [4096, 2] float64 ordered as [shell (0..63), ang (0..63)].
    """
    radii = cond_exp_chi2_radii(64)
    pts = np.empty((64, 64, 2), dtype=np.float64)
    ang_base = np.arange(64, dtype=np.float64) * (2.0 * math.pi / 64.0)
    for i in range(64):
        off = 2.0 * math.pi * ((i * PHI_INV) % 1.0) / 64.0
        th = ang_base + off
        pts[i, :, 0] = radii[i] * np.cos(th)
        pts[i, :, 1] = radii[i] * np.sin(th)
    return pts.reshape(4096, 2)


def make_points_polar_256x16() -> np.ndarray:
    """
    256 exact conditional-RMS chi(2) radial shells x 16 uniform angles per shell
    with golden-angle phase offset per shell.
    """
    radii = cond_exp_chi2_radii(256)
    pts = np.empty((256, 16, 2), dtype=np.float64)
    ang_base = np.arange(16, dtype=np.float64) * (2.0 * math.pi / 16.0)
    for i in range(256):
        off = 2.0 * math.pi * ((i * PHI_INV) % 1.0) / 16.0
        th = ang_base + off
        pts[i, :, 0] = radii[i] * np.cos(th)
        pts[i, :, 1] = radii[i] * np.sin(th)
    return pts.reshape(4096, 2)


def make_points_fib_2048x2() -> np.ndarray:
    """
    2048 exact conditional-RMS chi(2) radial shells x 2-fold antipodal symmetry (±p)
    with golden-angle progression.
    """
    radii = cond_exp_chi2_radii(2048)
    pts = np.empty((2048, 2, 2), dtype=np.float64)
    for i in range(2048):
        th = 2.0 * math.pi * ((i * PHI_INV) % 1.0)
        x = radii[i] * math.cos(th)
        y = radii[i] * math.sin(th)
        pts[i, 0] = (x, y)
        pts[i, 1] = (-x, -y)
    return pts.reshape(4096, 2)


def make_points_grid_64x64() -> np.ndarray:
    """Separable 64x64 1D Gaussian exact conditional-expectation quantiles."""
    # Exact inverse normal CDF via erfinv approximation (scipy-free using math.erfc Newton)
    def norm_ppf(p: float) -> float:
        # Acklam / bisection + Newton to 1e-15
        lo, hi = -10.0, 10.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            cdf = 0.5 * math.erfc(-mid / math.sqrt(2.0))
            if cdf < p:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    edges = [norm_ppf(i / 64.0) if 0 < i < 64 else (-1e9 if i == 0 else 1e9) for i in range(65)]
    vals = np.empty(64, dtype=np.float64)
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for i in range(64):
        a, b = edges[i], edges[i + 1]
        pa = 0.0 if i == 0 else inv_sqrt2pi * math.exp(-0.5 * a * a)
        pb = 0.0 if i == 63 else inv_sqrt2pi * math.exp(-0.5 * b * b)
        vals[i] = 64.0 * (pa - pb)
    gx, gy = np.meshgrid(vals, vals, indexing="ij")
    return np.stack([gx.reshape(-1), gy.reshape(-1)], axis=-1)


def _bij_mix12(x: int) -> int:
    """Strictly bijective 12-bit invertible permutation (xorshift + odd-mul rounds)."""
    x &= 0xFFF
    x ^= (x >> 6)
    x = (x * 0x5BD + 0x3A7) & 0xFFF
    x ^= (x >> 5)
    x = (x * 0x9E5 + 0x713) & 0xFFF
    x ^= (x >> 6)
    return x


def _bitrev(x: int, nbits: int) -> int:
    r = 0
    for _ in range(nbits):
        r = (r << 1) | (x & 1)
        x >>= 1
    return r


def _gray(x: int) -> int:
    return x ^ (x >> 1)


def _bij_mix_n(x: int, nbits: int) -> int:
    """Bijective invertible permutation on [0, 2^nbits - 1]."""
    mask = (1 << nbits) - 1
    half = max(1, nbits // 2)
    x &= mask
    x ^= (x >> half)
    x = (x * 0x5BD + 0x137) & mask
    x ^= (x >> max(1, nbits - half))
    x = (x * 0x9E5 + 0x2B1) & mask
    return x


def build_permutation(name: str, pts_kind: str) -> np.ndarray:
    """
    Build a strictly bijective permutation perm[4096] mapping 12-bit trellis state `st`
    to point index `perm[st]` in [0..4095].
    """
    perm = np.empty(4096, dtype=np.int64)
    if name == "feistel12":
        for st in range(4096):
            perm[st] = _bij_mix12(st)
    elif name == "knuth_odd":
        # Golden ratio odd multiplier mod 4096: 2531 (coprime to 4096)
        for st in range(4096):
            perm[st] = (st * 2531 + 137) & 0xFFF
    elif name == "mul_1297":
        # Optimal low-discrepancy stratified multiplicative bijection mod 4096
        # (equispaced radial quantiles x golden-angle spread across ALL B=1..7)
        for st in range(4096):
            perm[st] = (st * 1297 + 137) & 0xFFF
    elif name == "bitrev_gray":
        for st in range(4096):
            perm[st] = _bitrev(_gray(st), 12)
    elif name == "ungerboeck_polar":
        # Designed specifically for polar_1024x4 (idx = shell*4 + quad, where quad 0,2 are antipodal
        # and quad 0,1,2,3 are 0/90/180/270 deg) or polar_64x64 / polar_256x16!
        # In the 12-bit trellis, outgoing transitions from fixed `low` vary the TOP B bits:
        #   B=1 varies bit 11 (b11)
        #   B=2 varies bits 11..10 (b11, b10)
        #   B=3 varies bits 11..9
        #   B=4 varies bits 11..8
        if pts_kind == "polar_1024x4":
            for st in range(4096):
                b11 = (st >> 11) & 1       # flips antipodal sign (+180 deg -> quad ^= 2)
                b10 = (st >> 10) & 1       # rotates 90 deg (quad ^= 1)
                low10 = st & 0x3FF
                # Mix low10 with top bits so shell varies across transitions too, while
                # bit 9 flips inner/outer radial half (xor 512) and bit 8 flips quarter-shell (xor 256)!
                b9 = (st >> 9) & 1
                b8 = (st >> 8) & 1
                low8 = st & 0xFF
                # Bit-reverse + mix low8 for uniform shell coverage across neighboring states
                s_low = _bij_mix_n(low8, 8)
                # Interleave shells: top 2 bits of shell = (b9 ^ (s_low & 1), b8 ^ ((s_low >> 1) & 1))
                # Wait: keep exact bijection on low10 -> shell!
                # Map (b9, b8, low8) bijectively to shell in [0..1023]:
                # Let shell_band = (b9 << 1) | b8 (4 radial quartiles), shell_in_band = _bij_mix_n(low8, 8)
                # Also diversify shell slightly with (b11, b10) via reversible XOR on low8?
                # No: for exact antipodal ±p at B=1, keep SAME shell for b11=0 vs b11=1 (just quad^=2)
                # OR xor shell with small offset! Let's keep exact antipodal & 90-deg quadrant:
                quad = (b11 << 1) | b10  # 0=(c,s), 1=(-s,c), 2=(-c,-s), 3=(s,-c) -> b11 flips sign!
                # Actually rotate quad by (s_low & 3) so all 4 quadrants appear uniformly across states
                # while keeping b11 strictly +2 mod 4 (antipodal!) and b10 strictly +1 mod 4 (90 deg!):
                quad_rot = (quad + (s_low & 3)) & 3
                # Stratified radial quartile: b9 selects inner/outer half, b8 selects sub-half!
                shell = (b9 << 9) | (b8 << 8) | s_low
                perm[st] = (shell << 2) | quad_rot
        elif pts_kind == "polar_64x64":
            for st in range(4096):
                b11 = (st >> 11) & 1
                b10 = (st >> 10) & 1
                b9 = (st >> 9) & 1
                b8 = (st >> 8) & 1
                b7 = (st >> 7) & 1
                b6 = (st >> 6) & 1
                low6 = st & 0x3F
                m6 = _bij_mix_n(low6, 6)
                # 6-bit angle: top bits (b11, b10, b8) = 8 octants (b11 = +180 deg, b10 = +90 deg, b8 = +45 deg)
                ang = (b11 << 5) | (b10 << 4) | (b8 << 3) | (m6 & 7)
                # 6-bit radius: top bits (b9, b7, b6) = 8 radial octiles
                rad = (b9 << 5) | (b7 << 4) | (b6 << 3) | ((m6 >> 3) & 7)
                perm[st] = (rad << 6) | ang
        elif pts_kind == "polar_256x16":
            for st in range(4096):
                b11 = (st >> 11) & 1
                b10 = (st >> 10) & 1
                b9 = (st >> 9) & 1
                b8 = (st >> 8) & 1
                b7 = (st >> 7) & 1
                b6 = (st >> 6) & 1
                low6 = st & 0x3F
                m6 = _bij_mix_n(low6, 6)
                # 4-bit angle (16 angles): b11=+180, b10=+90, b8=+45, bit0=m6&1
                ang = (b11 << 3) | (b10 << 2) | (b8 << 1) | (m6 & 1)
                # 8-bit radius: b9 (inner/outer), b7, b6, remaining 5 bits of m6
                rad = (b9 << 7) | (b7 << 6) | (b6 << 5) | (m6 >> 1)
                perm[st] = (rad << 4) | ang
        else:
            for st in range(4096):
                perm[st] = _bij_mix12(st)
    elif name == "ungerboeck_antipodal_mix":
        # Best of BOTH worlds: top bit b11 = exact antipodal sign (-p vs +p) for B=1,
        # top 2 bits (b11,b10) = 4 exact 90-deg quadrants for B=2,
        # AND bits 9..0 undergo a full 10-bit bijective mix (with b9 flipping inner/outer half!)
        # so consecutive shifts decorrelate maximally like random coding!
        if pts_kind == "polar_1024x4":
            for st in range(4096):
                b11 = (st >> 11) & 1
                b10 = (st >> 10) & 1
                low10 = st & 0x3FF
                # Mix low9 first, preserve b9 as outer/inner shell flip!
                b9 = (st >> 9) & 1
                low9 = st & 0x1FF
                m9 = _bij_mix_n(low9, 9)
                shell = ((b9 ^ (m9 & 1)) << 9) | m9
                # Wait: (b9 ^ (m9&1)) is bijective in b9 for fixed m9! Let's make b9 pure half-flip:
                shell = (b9 << 9) | m9
                # Rotate quad by m9 to avoid axis alignment while keeping b11=+180, b10=+90!
                quad = (((b11 << 1) | b10) + (m9 >> 7)) & 3
                perm[st] = (shell << 2) | quad
        else:
            for st in range(4096):
                perm[st] = _bij_mix12(st)
    else:
        raise ValueError(f"Unknown permutation: {name}")

    assert len(set(perm.tolist())) == 4096, f"Permutation {name} is NOT a bijection!"
    return perm


def finalize_lut_f16(pts_f64: np.ndarray, perm: np.ndarray) -> tuple[np.ndarray, dict]:
    """
    Permute, normalize to exact unit RMS in FP16, ensure 4096/4096 strictly unique FP16 pairs,
    and return (lut_f16 [4096, 2], stats_dict).
    """
    p = pts_f64[perm].copy()
    # Subtract any residual tiny mean
    p -= p.mean(axis=0, keepdims=True)
    # Normalize RMS to 1.0000 in float64
    rms = math.sqrt(float(np.mean(p * p)))
    p /= rms

    # Convert to FP16 and fine-tune scale if needed so FP16 RMS == 1.0000
    f16 = p.astype(np.float16)
    rms16 = math.sqrt(float(np.mean(f16.astype(np.float64) ** 2)))
    if abs(rms16 - 1.0) > 1e-4:
        p /= rms16
        f16 = p.astype(np.float16)

    # Check uniqueness of FP16 pairs (viewed as uint32)
    u32 = f16.view(np.uint32).reshape(-1)
    n_uniq = int(np.unique(u32).size)
    if n_uniq < 4096:
        # Resolve any rare near-origin FP16 rounding collisions by nudging colliding entries by 1 ULP
        seen: set[int] = set()
        u16 = f16.view(np.uint16).reshape(4096, 2).copy()
        for idx in range(4096):
            key = int(u16[idx, 0]) | (int(u16[idx, 1]) << 16)
            if key not in seen:
                seen.add(key)
                continue
            # Try tiny 1-2 ULP nudges on x or y
            fixed = False
            for delta in (1, -1, 2, -2, 3, -3):
                for col in (0, 1):
                    cand = u16[idx].copy()
                    # Step magnitude in FP16 (sign-magnitude representation)
                    v = int(cand[col])
                    mag = v & 0x7FFF
                    sign = v & 0x8000
                    nmag = max(1, min(0x7BFF, mag + delta))
                    cand[col] = np.uint16(sign | nmag)
                    ckey = int(cand[0]) | (int(cand[1]) << 16)
                    if ckey not in seen:
                        u16[idx] = cand
                        seen.add(ckey)
                        fixed = True
                        break
                if fixed:
                    break
            assert fixed, f"Failed to resolve FP16 collision at idx={idx}"
        f16 = u16.view(np.float16).reshape(4096, 2)
        u32 = f16.view(np.uint32).reshape(-1)
        n_uniq = int(np.unique(u32).size)

    f64 = f16.astype(np.float64)
    mean_x = float(f64[:, 0].mean())
    mean_y = float(f64[:, 1].mean())
    var_x = float(np.mean((f64[:, 0] - mean_x) ** 2))
    var_y = float(np.mean((f64[:, 1] - mean_y) ** 2))
    cov_xy = float(np.mean((f64[:, 0] - mean_x) * (f64[:, 1] - mean_y)))
    rms_final = math.sqrt(float(np.mean(f64 * f64)))
    m4 = float(np.mean(f64 ** 4))
    kurt = m4 / (rms_final ** 4)
    max_abs = float(np.max(np.abs(f64)))

    # Check trellis diversity: mean L2 distance between outgoing states at B=1 and B=2
    # At B=1: pairs (low, low | 2048)
    d_b1 = float(np.mean(np.linalg.norm(f64[:2048] - f64[2048:], axis=-1)))
    # At B=2: 4 outgoing states per low -> mean pairwise L2 distance
    f_b2 = f64.reshape(4, 1024, 2)
    d_b2_list = []
    for a in range(4):
        for b in range(a + 1, 4):
            d_b2_list.append(np.linalg.norm(f_b2[a] - f_b2[b], axis=-1))
    d_b2 = float(np.mean(d_b2_list))

    stats = {
        "unique_pairs": n_uniq,
        "rms": rms_final,
        "mean_x": mean_x,
        "mean_y": mean_y,
        "var_x": var_x,
        "var_y": var_y,
        "cov_xy": cov_xy,
        "kurt": kurt,
        "max_abs": max_abs,
        "b1_branch_dist": d_b1,
        "b2_branch_dist": d_b2,
    }
    return np.ascontiguousarray(f16, dtype="<f2"), stats


def build_candidate(pts_kind: str, perm_kind: str) -> tuple[np.ndarray, dict]:
    if pts_kind == "polar_1024x4":
        pts = make_points_polar_1024x4()
    elif pts_kind == "polar_64x64":
        pts = make_points_polar_64x64()
    elif pts_kind == "polar_256x16":
        pts = make_points_polar_256x16()
    elif pts_kind == "fib_2048x2":
        pts = make_points_fib_2048x2()
    elif pts_kind == "grid_64x64":
        pts = make_points_grid_64x64()
    else:
        raise ValueError(f"Unknown points kind: {pts_kind}")
    perm = build_permutation(perm_kind, pts_kind)
    return finalize_lut_f16(pts, perm)


def benchmark_candidates(so_path: Path) -> tuple[str, str, np.ndarray, dict]:
    """Benchmark candidate point sets + state permutations on GPU across B=1..7."""
    import torch

    device = torch.device("cuda")
    lib = ctypes.CDLL(str(so_path))
    lib.launch_apex_v3_unpack_lut4096.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.launch_apex_v3_precompute_lut256.argtypes = [ctypes.c_void_p] * 3
    lib.launch_apex_v3_row.argtypes = (
        [ctypes.c_int] + [ctypes.c_void_p] * 7 + [ctypes.c_int] * 6
    )
    lib.qtip_apex_v3_dequant_plane.argtypes = (
        [ctypes.c_int] + [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_int]
    )

    torch.manual_seed(2026)
    N, K = 512, 2304
    W = torch.randn((N, K), device=device, dtype=torch.float32) * 0.02
    row_rms = W.pow(2).mean(dim=-1).sqrt().clamp(min=1e-8)
    bt_buf = torch.empty((512 * (4 * 64 + 16) * 256,), device=device, dtype=torch.uint8)

    # Approximate D_emp for scale-consistent init_row_sc
    d_est = {1: 0.533, 2: 0.281, 3: 0.144, 4: 0.0755, 5: 0.040, 6: 0.021, 7: 0.0115}

    def eval_lut_u32(lut_u32_t: torch.Tensor, P_st: torch.Tensor) -> dict[int, float]:
        cb_rms = float((P_st.pow(2).sum(-1).mean() / 2.0).sqrt().item())
        snrs = {}
        for b in (1, 2, 3, 4, 5, 6, 7):
            im = math.sqrt(1.0 - d_est[b])
            init_sc = (row_rms / cb_rms * im).contiguous()
            packed = torch.empty((N, (K // 128) * 8 * b), device=device, dtype=torch.uint8)
            rsc = torch.empty((N,), device=device, dtype=torch.float32)
            lib.launch_apex_v3_row(
                b, W.data_ptr(), init_sc.data_ptr(), P_st.data_ptr(),
                bt_buf.data_ptr(), packed.data_ptr(), rsc.data_ptr(), 0,
                N, K, 4, 512, 16, 1,
            )
            W_hat = torch.empty_like(W)
            lib.qtip_apex_v3_dequant_plane(
                b, lut_u32_t.data_ptr(), packed.data_ptr(), rsc.data_ptr(),
                W_hat.data_ptr(), N, K,
            )
            torch.cuda.synchronize()
            mse = float((W - W_hat).pow(2).sum().item())
            sig = float(W.pow(2).sum().item())
            snrs[b] = 10.0 * math.log10(sig / max(mse, 1e-12))
        return snrs

    # Also test legacy V2 lut256 as reference baseline
    v2_lut_env = os.environ.get("FLUX_V2_LUT_PATH", "")
    v2_lut_path = Path(v2_lut_env) if v2_lut_env else None
    if v2_lut_path is not None and v2_lut_path.is_file():
        lut256_t = torch.from_numpy(np.fromfile(v2_lut_path, dtype=np.uint32).copy()).to(device)
        P_v2 = torch.empty((4096, 2), device=device, dtype=torch.float32)
        L_v2 = torch.empty((4096,), device=device, dtype=torch.uint32)
        lib.launch_apex_v3_precompute_lut256(lut256_t.data_ptr(), P_v2.data_ptr(), L_v2.data_ptr())
        torch.cuda.synchronize()
        v2_snrs = eval_lut_u32(L_v2, P_v2)
        print(
            f"{'V2_hash_lut256 (1765 uniq)':34s} | "
            + " ".join(f"B{b}={v2_snrs[b]:5.2f}" for b in range(1, 8))
            + f" | avg={np.mean(list(v2_snrs.values())):5.3f}",
            flush=True,
        )

    candidates = [
        ("fib_2048x2", "mul_1297"),
        ("fib_2048x2", "knuth_odd"),
        ("fib_2048x2", "feistel12"),
        ("polar_1024x4", "mul_1297"),
        ("polar_1024x4", "knuth_odd"),
        ("polar_1024x4", "feistel12"),
        ("polar_1024x4", "ungerboeck_antipodal_mix"),
        ("polar_64x64", "feistel12"),
        ("polar_256x16", "feistel12"),
        ("grid_64x64", "feistel12"),
        ("polar_1024x4", "bitrev_gray"),
    ]

    best_score = -1e9
    best_cfg = None
    P_st = torch.empty((4096, 2), device=device, dtype=torch.float32)

    for pts_k, perm_k in candidates:
        lut_f16, stats = build_candidate(pts_k, perm_k)
        lut_u32 = torch.from_numpy(lut_f16.view(np.uint32).reshape(-1).copy()).to(device)
        lib.launch_apex_v3_unpack_lut4096(lut_u32.data_ptr(), P_st.data_ptr())
        torch.cuda.synchronize()
        snrs = eval_lut_u32(lut_u32, P_st)
        # Weight B=1..4 slightly higher (95%+ of MoE traffic sits in B=1..4) while reporting unweighted avg too
        w_score = (
            0.20 * snrs[1] + 0.25 * snrs[2] + 0.20 * snrs[3] + 0.15 * snrs[4]
            + 0.10 * snrs[5] + 0.05 * snrs[6] + 0.05 * snrs[7]
        )
        avg = float(np.mean(list(snrs.values())))
        label = f"{pts_k}+{perm_k}"
        print(
            f"{label:34s} | "
            + " ".join(f"B{b}={snrs[b]:5.2f}" for b in range(1, 8))
            + f" | avg={avg:5.3f} | u={stats['unique_pairs']} kurt={stats['kurt']:.3f}",
            flush=True,
        )
        if w_score > best_score:
            best_score = w_score
            best_cfg = (pts_k, perm_k, lut_f16, stats)

    assert best_cfg is not None
    print(f"\nWINNER: {best_cfg[0]} + {best_cfg[1]} (weighted SQNR={best_score:.4f} dB)", flush=True)
    return best_cfg


def main() -> None:
    ap = argparse.ArgumentParser(description="Build bijective zero-collision qtip_lut4096_f16.bin")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--points", type=str, default="fib_2048x2",
                    choices=["polar_1024x4", "polar_64x64", "polar_256x16", "fib_2048x2", "grid_64x64"])
    ap.add_argument("--perm", type=str, default="mul_1297",
                    choices=["mul_1297", "feistel12", "knuth_odd", "bitrev_gray", "ungerboeck_polar", "ungerboeck_antipodal_mix"])
    ap.add_argument("--benchmark", action="store_true",
                    help="Benchmark all point sets & permutations on GPU and save the winner")
    ap.add_argument("--so-path", type=Path, default=DEFAULT_SO)
    args = ap.parse_args()

    if args.benchmark:
        pts_k, perm_k, lut_f16, stats = benchmark_candidates(args.so_path)
    else:
        pts_k, perm_k = args.points, args.perm
        lut_f16, stats = build_candidate(pts_k, perm_k)

    raw = lut_f16.tobytes()
    assert len(raw) == 4096 * 2 * 2 == 16384, f"Expected 16384 bytes, got {len(raw)}"
    assert stats["unique_pairs"] == 4096, f"Expected 4096 unique pairs, got {stats['unique_pairs']}"
    assert abs(stats["rms"] - 1.0) < 1e-3, f"RMS {stats['rms']} not unit"
    assert abs(stats["mean_x"]) < 1e-3 and abs(stats["mean_y"]) < 1e-3, "Non-zero mean"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".bin.tmp")
    tmp.write_bytes(raw)
    tmp.replace(args.out)

    print(
        f"Wrote {args.out} ({len(raw)} bytes) [{pts_k} + {perm_k}]\n"
        f"  unique_pairs   = {stats['unique_pairs']} / 4096\n"
        f"  rms            = {stats['rms']:.6f}\n"
        f"  mean           = ({stats['mean_x']:+.6f}, {stats['mean_y']:+.6f})\n"
        f"  var_x, var_y   = ({stats['var_x']:.6f}, {stats['var_y']:.6f}), cov_xy={stats['cov_xy']:+.6f}\n"
        f"  kurtosis       = {stats['kurt']:.4f} (ideal 2D Gaussian = 3.0000)\n"
        f"  max_abs        = {stats['max_abs']:.4f}\n"
        f"  branch_dist    = B1:{stats['b1_branch_dist']:.3f}, B2:{stats['b2_branch_dist']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
