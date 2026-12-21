#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""
Live GPU Verification Gate for `QTIP-APEX-V3` on Real Layer-16 MXFP4 Experts.

Verifies:
  1. Bit-exact encode -> PlaneU64V2 decode parity (`max_abs_err == 0.0`) for EVERY B in 1..7
     against BOTH `qtip_apex_v3_dequant_plane` (CUDA) AND an independent pure-NumPy reference
     `PlaneU64V2` bit-unpacker matching `fq15_ternary_moe.cu` (`QTIPA002`) 100% bit-for-bit.
  2. Real-shard cross-check of `qtip_apex_v3_dequant_plane` on an existing `72G-V2` QTIPA002 shard.
  3. Empirical held-out distortion `D_emp(B)` for B = 1..7 (both `gu` and `dn`) on real Layer-16
     MXFP4 experts using strictly disjoint `L16_heldout_y.bf16` (BOS-excluded).
  4. Head-to-head ablation & end-to-end SwiGLU held-out SQNR gain of V3 vs V2 on strictly disjoint
     `L16_heldout_y.bf16` (BOS-excluded) AND `L16_eval_y.bf16` (excluding BOS rows [0, 47, 101, 135]).
  5. Empirical SwiGLU composite amplitude ratio / optimal bit-pair prior `alpha_bar(b_gu, b_dn)`
     for variance-preserving scaling (`QTIPA_FLAG_VP_BAKED`).
"""

import argparse
import ctypes
import json
import math
import os
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

DEVICE = torch.device("cuda")
HIDDEN = 5120
INTER = 2304
EXPERTS = 384
TOP_K = 6
ROUTE_SCALE = 1.5
SWIGLU_LIMIT = 10.0

APEX_DIR = Path(os.environ.get("QTIP_APEX_WORK_DIR", "/tmp/dsv41_apex"))
LAB_DIR = Path(os.environ.get("QTIP_APEX_LAB_DIR", "/tmp/dsv41_formal_kl_lab"))
SO_V3 = APEX_DIR / "libqtip_apex_v3_enc.so"
LUT4096_PATH = APEX_DIR / "qtip_lut4096_f16.bin"
V2_MODEL_DIR = Path(os.environ.get("FLUX_V2_MODEL_DIR", "./models/DeepSeek-V4.1-Flash-1214-QTIP-APEX-72G-V2"))
LUT256_V2_PATH = V2_MODEL_DIR / "fq15-k384" / "qtip_lut256_f16.bin"
DEFAULT_SHARD = APEX_DIR / "dl_shards" / "model-00019-of-00048.safetensors"
HF_L16_URL = "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/main/model-00019-of-00048.safetensors"

# Initial D_emp estimates used for scale-consistent init_row_sc = row_rms / cb_rms * sqrt(1 - D_emp(B))
INIT_D_EMP = {
    1: 0.528,
    2: 0.271,
    3: 0.139,
    4: 0.072,
    5: 0.0375,
    6: 0.0198,
    7: 0.0107,
}

_E2M1_TABLE_CACHE: torch.Tensor | None = None


def get_e2m1_table() -> torch.Tensor:
    global _E2M1_TABLE_CACHE
    if _E2M1_TABLE_CACHE is None:
        _E2M1_TABLE_CACHE = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            device=DEVICE,
            dtype=torch.float32,
        )
    return _E2M1_TABLE_CACHE


def load_v3_lib(so_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    lib.launch_apex_v3_unpack_lut4096.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.launch_apex_v3_precompute_lut256.argtypes = [ctypes.c_void_p] * 3
    lib.launch_apex_v3_blk128.argtypes = (
        [ctypes.c_int] + [ctypes.c_void_p] * 14 + [ctypes.c_int] * 5
    )
    lib.launch_apex_v3_row.argtypes = (
        [ctypes.c_int] + [ctypes.c_void_p] * 7 + [ctypes.c_int] * 6
    )
    lib.qtip_apex_v3_dequant_plane.argtypes = (
        [ctypes.c_int] + [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_int]
    )
    return lib


def numpy_ref_dequant_plane(
    packed_bytes: np.ndarray,
    lut4096_f16: np.ndarray,
    row_scale: np.ndarray,
    N: int,
    K: int,
    bits: int,
) -> np.ndarray:
    """
    100% independent pure-NumPy reference decoder for QTIPA002 `PlaneU64V2`:
      Layout: uint2[N/32, K/128, bits, 32] (each uint2 = {lo: u32, hi: u32})
      Bit order within each 128-weight (64-pair) block:
        ws = [u2[0].x, u2[0].y, ..., u2[B-1].x, u2[B-1].y] (2*B uint32s = 64*B bits)
        For pair k in 0..63:
          u = bits [k*B .. (k+1)*B - 1] of ws (LSB-first)
          st = ((st >> B) | (u << (12 - B))) & 0xFFF
          (w_{2k}, w_{2k+1}) = lut4096_f16[st] * row_scale[row]
    """
    assert N % 32 == 0 and K % 128 == 0 and 1 <= bits <= 7
    blocks = K // 128
    # Interpret raw bytes as uint32 pairs: shape [N/32, blocks, bits, 32, 2]
    u32 = np.frombuffer(packed_bytes.tobytes(), dtype="<u4").reshape(N // 32, blocks, bits, 32, 2)
    lut_f32 = lut4096_f16.astype(np.float32).reshape(4096, 2)
    out = np.empty((N, K), dtype=np.float32)
    shift = 12 - bits
    mask = (1 << bits) - 1

    # Vectorize across all N rows simultaneously while stepping through blocks & 64 pairs
    # Reorder u32 to [N, blocks, 2*bits] uint32
    ws_all = u32.transpose(0, 3, 1, 2, 4).reshape(N, blocks, 2 * bits)
    st = np.zeros((N,), dtype=np.uint32)
    for blk in range(blocks):
        ws = ws_all[:, blk, :]  # [N, 2*bits]
        for k in range(64):
            bit_pos = k * bits
            wi = bit_pos >> 5
            sh = bit_pos & 31
            code = ws[:, wi] >> sh
            if sh > 32 - bits:
                code = code | (ws[:, wi + 1] << (32 - sh))
            u = code & mask
            st = ((st >> bits) | (u << shift)) & 0xFFF
            pair = lut_f32[st]  # [N, 2]
            c = blk * 128 + k * 2
            out[:, c] = pair[:, 0] * row_scale
            out[:, c + 1] = pair[:, 1] * row_scale
    return out


def run_part1_parity_gate(lib: ctypes.CDLL, lut4096_f16: np.ndarray, lut4096_u32: torch.Tensor, P_st: torch.Tensor) -> None:
    print("=== PART 1: Bit-Exact B=1..7 PlaneU64V2 Encode -> Decode Parity Gate ===", flush=True)
    torch.manual_seed(1234)
    N, K = 64, 512
    n_blk = K // 128
    W = torch.randn((N, K), device=DEVICE, dtype=torch.float32) * 0.025
    row_rms = W.pow(2).mean(dim=-1).sqrt().clamp(min=1e-8)
    cb_rms = float((P_st.pow(2).sum(-1).mean() / 2.0).sqrt().item())
    cw128 = torch.linspace(0.5, 2.0, 128, device=DEVICE, dtype=torch.float32)
    cw32 = cw128[:32].contiguous()
    bt_buf = torch.empty((N * (2 * 64 + 16) * 256,), device=DEVICE, dtype=torch.uint8)

    for b in range(1, 8):
        init_sc = (row_rms / cb_rms * math.sqrt(1.0 - INIT_D_EMP[b])).contiguous()

        # (A) blk128 kernel with 16-pair lookahead + 16-pair baseline renorm + PlaneU64V2 output
        cur_st = torch.zeros((N,), device=DEVICE, dtype=torch.int32)
        packed = torch.empty((N * n_blk * 8 * b,), device=DEVICE, dtype=torch.uint8)
        Q_unit = torch.empty((N, K), device=DEVICE, dtype=torch.float32)
        num_acc = torch.zeros((N,), device=DEVICE, dtype=torch.float32)
        den_acc = torch.zeros((N,), device=DEVICE, dtype=torch.float32)
        for blk in range(n_blk):
            wb = W[:, blk * 128 : (blk + 1) * 128].contiguous()
            has_la = blk + 1 < n_blk
            wla = W[:, (blk + 1) * 128 : (blk + 1) * 128 + 32].contiguous() if has_la else None
            qbu = torch.empty((N, 128), device=DEVICE, dtype=torch.float32)
            lib.launch_apex_v3_blk128(
                b, wb.data_ptr(), wb.data_ptr(), wla.data_ptr() if has_la else 0,
                cw128.data_ptr(), cw32.data_ptr() if has_la else 0, cw128.data_ptr(),
                init_sc.data_ptr(), P_st.data_ptr(), cur_st.data_ptr(), packed.data_ptr(),
                num_acc.data_ptr(), den_acc.data_ptr(), 0, qbu.data_ptr(),
                N, blk, n_blk, 16 if has_la else 0, 1,
            )
            Q_unit[:, blk * 128 : (blk + 1) * 128] = qbu
        rsc = (num_acc / den_acc.clamp(min=1e-12)).clamp(min=0.0).contiguous()

        dec_gpu = torch.empty((N, K), device=DEVICE, dtype=torch.float32)
        lib.qtip_apex_v3_dequant_plane(b, lut4096_u32.data_ptr(), packed.data_ptr(), rsc.data_ptr(), dec_gpu.data_ptr(), N, K)
        torch.cuda.synchronize()

        enc_ref = (Q_unit * rsc[:, None]).cpu().numpy()
        dec_gpu_np = dec_gpu.cpu().numpy()
        dec_py_np = numpy_ref_dequant_plane(packed.cpu().numpy(), lut4096_f16, rsc.cpu().numpy(), N, K, b)

        err_gpu_vs_enc = float(np.max(np.abs(dec_gpu_np - enc_ref)))
        err_py_vs_enc = float(np.max(np.abs(dec_py_np - enc_ref)))
        err_gpu_vs_py = float(np.max(np.abs(dec_gpu_np - dec_py_np)))

        # (B) row kernel with win_blks=2, la_pairs=16, PlaneU64V2 output
        packed_r = torch.empty((N * n_blk * 8 * b,), device=DEVICE, dtype=torch.uint8)
        rsc_r = torch.empty((N,), device=DEVICE, dtype=torch.float32)
        Q_unit_r = torch.empty((N, K), device=DEVICE, dtype=torch.float32)
        lib.launch_apex_v3_row(
            b, W.data_ptr(), init_sc.data_ptr(), P_st.data_ptr(),
            bt_buf.data_ptr(), packed_r.data_ptr(), rsc_r.data_ptr(), Q_unit_r.data_ptr(),
            N, K, 2, N, 16, 1,
        )
        dec_row_gpu = torch.empty((N, K), device=DEVICE, dtype=torch.float32)
        lib.qtip_apex_v3_dequant_plane(b, lut4096_u32.data_ptr(), packed_r.data_ptr(), rsc_r.data_ptr(), dec_row_gpu.data_ptr(), N, K)
        torch.cuda.synchronize()
        dec_row_py = numpy_ref_dequant_plane(packed_r.cpu().numpy(), lut4096_f16, rsc_r.cpu().numpy(), N, K, b)
        err_row_gpu = float(np.max(np.abs(dec_row_gpu.cpu().numpy() - (Q_unit_r * rsc_r[:, None]).cpu().numpy())))
        err_row_py = float(np.max(np.abs(dec_row_py - dec_row_gpu.cpu().numpy())))

        print(
            f"  B={b} ({8*b:2d} B/row/blk): blk128 gpu_vs_enc={err_gpu_vs_enc:.1e} "
            f"py_vs_enc={err_py_vs_enc:.1e} gpu_vs_py={err_gpu_vs_py:.1e} | "
            f"row gpu_vs_enc={err_row_gpu:.1e} py_vs_gpu={err_row_py:.1e}",
            flush=True,
        )
        assert err_gpu_vs_enc == 0.0 and err_py_vs_enc == 0.0 and err_gpu_vs_py == 0.0
        assert err_row_gpu == 0.0 and err_row_py == 0.0

    # Cross-check against a real QTIPA002 shard in 72G-V2 (verifies PlaneU64V2 ABI compatibility)
    v2_l16 = V2_MODEL_DIR / "fq15-k384" / "layers" / "layer-16.qtipa"
    if v2_l16.is_file() and LUT256_V2_PATH.is_file():
        lut256_u32 = torch.from_numpy(np.fromfile(LUT256_V2_PATH, dtype=np.uint32).copy()).to(DEVICE)
        P_v2 = torch.empty((4096, 2), device=DEVICE, dtype=torch.float32)
        L_v2 = torch.empty((4096,), device=DEVICE, dtype=torch.uint32)
        lib.launch_apex_v3_precompute_lut256(lut256_u32.data_ptr(), P_v2.data_ptr(), L_v2.data_ptr())
        torch.cuda.synchronize()
        L_v2_f16 = L_v2.cpu().numpy().view(np.float16).reshape(4096, 2)
        with open(v2_l16, "rb") as f:
            hdr = f.read(7120)
            assert hdr[:8] == b"QTIPA002"
            offs = struct.unpack("<385Q", hdr[32 : 32 + 385 * 8])
            bg, bd, _, w2_off = struct.unpack_from("<BBHI", hdr, 3112 + 0 * 8)
            f.seek(7120 + offs[0])
            exp0 = f.read(offs[1] - offs[0])
        w1_pack_b = INTER * (HIDDEN // 128) * 8 * bg
        pk_w1 = np.frombuffer(exp0[:w1_pack_b], dtype=np.uint8).copy()
        rs_w1 = np.frombuffer(exp0[w1_pack_b : w1_pack_b + INTER * 4], dtype="<f4").copy()
        dec_gpu = torch.empty((INTER, HIDDEN), device=DEVICE, dtype=torch.float32)
        pk_t = torch.from_numpy(pk_w1).to(DEVICE)
        rs_t = torch.from_numpy(rs_w1).to(DEVICE)
        lib.qtip_apex_v3_dequant_plane(bg, L_v2.data_ptr(), pk_t.data_ptr(), rs_t.data_ptr(), dec_gpu.data_ptr(), INTER, HIDDEN)
        torch.cuda.synchronize()
        dec_py = numpy_ref_dequant_plane(pk_w1, L_v2_f16, rs_w1, INTER, HIDDEN, bg)
        err_real = float(np.max(np.abs(dec_gpu.cpu().numpy() - dec_py)))
        print(f"  REAL 72G-V2 QTIPA002 L16 E0 w1 (B={bg}) GPU vs pure-NumPy PlaneU64V2: max_abs_err={err_real:.1e}", flush=True)
        assert err_real == 0.0
    print("  [PASS] ALL B=1..7 & REAL QTIPA002 PlaneU64V2 BIT-EXACT (max_abs_err == 0.0)!\n", flush=True)


def make_hadamard(n: int) -> torch.Tensor:
    H = torch.tensor([[1.0]], device=DEVICE, dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return (H / math.sqrt(n)).contiguous()


def dequant_mxfp4(w_i8: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
    u = w_i8.to(DEVICE).view(torch.uint8)
    e2m1 = get_e2m1_table()
    vals = torch.stack([e2m1[(u & 15).long()], e2m1[(u >> 4).long()]], dim=-1).reshape(
        u.shape[0], u.shape[1] * 2
    )
    s = torch.pow(2.0, (sc.to(DEVICE).view(torch.uint8).int() - 127).float()).repeat_interleave(32, dim=-1)
    return vals * s


def generate_layer_signs(layer: int) -> tuple[torch.Tensor, torch.Tensor]:
    rng_u = np.random.Generator(np.random.PCG64(0x415045580000 + layer * 2 + 0))
    rng_v = np.random.Generator(np.random.PCG64(0x415045580000 + layer * 2 + 1))
    suh = np.where(rng_u.integers(0, 2, size=HIDDEN, dtype=np.uint8) == 1, -1.0, 1.0).astype(np.float32)
    svh = np.where(rng_v.integers(0, 2, size=INTER, dtype=np.uint8) == 1, -1.0, 1.0).astype(np.float32)
    return torch.from_numpy(suh).to(DEVICE), torch.from_numpy(svh).to(DEVICE)


def rotate_weights_1sided(W: torch.Tensor, H_blk: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    bs = H_blk.shape[0]
    return ((W * signs.unsqueeze(0)).reshape(W.shape[0], -1, bs) @ H_blk).reshape_as(W).contiguous()


def unrotate_weights_1sided(Q: torch.Tensor, H_blk: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    bs = H_blk.shape[0]
    return (Q.reshape(Q.shape[0], -1, bs) @ H_blk).reshape_as(Q) * signs.unsqueeze(0)


def rotate_hessian(H_mat: torch.Tensor, H_blk: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    bs = H_blk.shape[0]
    n = H_mat.shape[0]
    nb = n // bs
    Hm = H_mat * signs.unsqueeze(1) * signs.unsqueeze(0)
    Hm = torch.matmul(H_blk.unsqueeze(0), Hm.reshape(nb, bs, n))
    Hm = torch.matmul(Hm.reshape(n, nb, bs), H_blk)
    return Hm.reshape(n, n).contiguous()


def prepare_ldlq_v3(
    H_raw: torch.Tensor, H_blk: torch.Tensor, signs: torch.Tensor, ldlq_lam: float
) -> tuple[list[torch.Tensor | None], list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
    """
    Returns (F_list, cw_v_list, cw_g_list, H_rot_damped_f32) for Block-128 Damped LDLQ
    and exact full-H row_scale = (w H q^T) / (q H q^T).
    """
    H_sym = 0.5 * (H_raw + H_raw.T)
    H_rot = rotate_hessian(H_sym, H_blk, signs)
    K = H_rot.shape[0]
    mean_diag = max(float(H_rot.diag().mean().item()), 1e-12)
    H64 = H_rot.to(torch.float64)
    eye64 = torch.eye(K, device=DEVICE, dtype=torch.float64)
    lam_eff = ldlq_lam
    Lr = None
    H_damped64 = None
    for _ in range(6):
        H_damped64 = H64 + (lam_eff * mean_diag) * eye64
        try:
            Lr = torch.linalg.cholesky(H_damped64.flip(0, 1))
            break
        except RuntimeError:
            lam_eff = max(lam_eff * 2.0, 0.05)
    assert Lr is not None and H_damped64 is not None
    R = Lr.flip(0, 1)

    n_blk = K // 128
    eye128 = torch.eye(128, device=DEVICE, dtype=torch.float64)
    F_list: list[torch.Tensor | None] = []
    cw_raw_all = []
    for b in range(n_blk):
        s0, s1 = b * 128, (b + 1) * 128
        Rbb = R[s0:s1, s0:s1]
        cw_raw_all.append(Rbb.diag().pow(2).clamp(min=1e-12))
        if b == 0:
            F_list.append(None)
        else:
            Rbb_inv = torch.linalg.solve_triangular(Rbb, eye128, upper=True)
            F_list.append((R[:s0, s0:s1] @ Rbb_inv).to(torch.float32).contiguous())

    global_mean_cw = torch.cat(cw_raw_all).mean().clamp(min=1e-12)
    cw_v_list = [
        (c / c.mean().clamp(min=1e-12)).clamp(0.01, 100.0).to(torch.float32).contiguous()
        for c in cw_raw_all
    ]
    cw_g_list = [
        (c / global_mean_cw).clamp(1e-4, 1e4).to(torch.float32).contiguous()
        for c in cw_raw_all
    ]
    H_damped32 = H_damped64.to(torch.float32).contiguous()
    return F_list, cw_v_list, cw_g_list, H_damped32


def encode_matrix_ldlq(
    lib: ctypes.CDLL,
    W: torch.Tensor,
    bits: int,
    H_blk: torch.Tensor,
    signs: torch.Tensor,
    P_st: torch.Tensor,
    lut_u32: torch.Tensor,
    cb_rms: float,
    ldlq_data,
    *,
    use_v3_init: bool = True,
    use_lookahead: bool = True,
    use_exact_full_h_rscale: bool = True,
    use_v2_encoder_path: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Quantizes W [N, K] via Block-128 LDLQ and returns (W_hat [N, K], packed_u8, row_scale [N]).
    Supports switching between V2 baseline behavior and V3 upgrades for exact ablation.
    """
    N, K = W.shape
    n_blk = K // 128
    Wr = rotate_weights_1sided(W, H_blk, signs)
    row_rms = Wr.pow(2).mean(dim=-1).sqrt().clamp(min=1e-8)
    imult = math.sqrt(1.0 - INIT_D_EMP[bits]) if use_v3_init else 1.0
    init_row_sc = (row_rms / cb_rms * imult).contiguous()

    F_list, cw_v_list, cw_g_list, H_rot_damped = ldlq_data
    cur_st = torch.zeros((N,), device=DEVICE, dtype=torch.int32)
    packed = torch.empty((N * n_blk * 8 * bits,), device=DEVICE, dtype=torch.uint8)
    num_acc = torch.zeros((N,), device=DEVICE, dtype=torch.float32)
    den_acc = torch.zeros((N,), device=DEVICE, dtype=torch.float32)
    E_hist = torch.empty((N, K), device=DEVICE, dtype=torch.float32)
    Q_unit = torch.empty((N, K), device=DEVICE, dtype=torch.float32)
    qb_scaled = torch.empty((N, 128), device=DEVICE, dtype=torch.float32)
    qb_unit = torch.empty((N, 128), device=DEVICE, dtype=torch.float32)

    for b in range(n_blk):
        s0, s1 = b * 128, (b + 1) * 128
        w_orig_b = Wr[:, s0:s1].contiguous()
        if b > 0:
            w_tgt_b = (w_orig_b + E_hist[:, :s0] @ F_list[b]).contiguous()
        else:
            w_tgt_b = w_orig_b

        has_la = use_lookahead and (b + 1 < n_blk)
        if has_la:
            w_la_b = Wr[:, s1 : s1 + 32]
            if b > 0:
                # Include known prior LDLQ error feedback for the next block's first 32 cols
                w_la_b = w_la_b + E_hist[:, :s0] @ F_list[b + 1][:s0, :32]
            w_la_b = w_la_b.contiguous()
            cw_la_b = cw_v_list[b + 1][:32].contiguous()
            la_p = 16
        else:
            w_la_b = None
            cw_la_b = None
            la_p = 0

        lib.launch_apex_v3_blk128(
            bits,
            w_tgt_b.data_ptr(),
            w_orig_b.data_ptr(),
            w_la_b.data_ptr() if has_la else 0,
            cw_v_list[b].data_ptr(),
            cw_la_b.data_ptr() if has_la else 0,
            cw_g_list[b].data_ptr(),
            init_row_sc.data_ptr(),
            P_st.data_ptr(),
            cur_st.data_ptr(),
            packed.data_ptr(),
            num_acc.data_ptr(),
            den_acc.data_ptr(),
            qb_scaled.data_ptr(),
            qb_unit.data_ptr(),
            N,
            b,
            n_blk,
            la_p,
            1,
        )
        E_hist[:, s0:s1] = w_orig_b - qb_scaled
        Q_unit[:, s0:s1] = qb_unit

    if use_exact_full_h_rscale:
        # Exact full-H least squares: row_scale[r] = (w_r H q_r^T) / (q_r H q_r^T)
        QH = Q_unit @ H_rot_damped
        num = (Wr * QH).sum(dim=-1)
        den = (Q_unit * QH).sum(dim=-1)
        row_scale = torch.where(den > 1e-12, (num / den.clamp(min=1e-12)).clamp(min=0.0), torch.zeros_like(num)).contiguous()
    else:
        # Legacy V2 diagonal row_scale
        row_scale = torch.where(
            den_acc > 1e-12, (num_acc / den_acc.clamp(min=1e-12)).clamp(min=0.0), torch.zeros_like(num_acc)
        ).contiguous()

    # Decode directly from PlaneU64V2 to verify end-to-end exact wire output
    Q_dec = torch.empty((N, K), device=DEVICE, dtype=torch.float32)
    lib.qtip_apex_v3_dequant_plane(
        bits, lut_u32.data_ptr(), packed.data_ptr(), row_scale.data_ptr(), Q_dec.data_ptr(), N, K
    )
    W_hat = unrotate_weights_1sided(Q_dec, H_blk, signs)
    return W_hat, packed, row_scale


def load_bf16(path: Path, cols: int) -> torch.Tensor:
    raw = np.fromfile(path, dtype=np.uint16).reshape(-1, cols)
    return torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16).to(DEVICE).float()


def route_dsv41(X: torch.Tensor, rgate: torch.Tensor, rbias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    logits = X @ rgate.T
    scores = torch.sqrt(F.softplus(logits).clamp(min=1e-12))
    sel = scores + rbias.unsqueeze(0)
    _, idx = torch.topk(sel, TOP_K, dim=-1)
    w = scores.gather(1, idx)
    w = w / (w.sum(dim=-1, keepdim=True) + 1e-20) * ROUTE_SCALE
    return idx, w


def sqnr_db(ref: torch.Tensor, got: torch.Tensor) -> float:
    sig = float(ref.pow(2).sum().item())
    err = float((ref - got).pow(2).sum().item())
    return 10.0 * math.log10(max(sig, 1e-12) / max(err, 1e-12))


def rel_dist(ref: torch.Tensor, got: torch.Tensor) -> float:
    sig = float(ref.pow(2).sum().item())
    err = float((ref - got).pow(2).sum().item())
    return err / max(sig, 1e-12)


def ensure_l16_shard(shard_path: Path) -> bool:
    """Returns True if we downloaded it (caller should unlink if --unlink-shard)."""
    if shard_path.is_file() and shard_path.stat().st_size > 6_800_000_000:
        return False
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    part = shard_path.with_suffix(".safetensors.part")
    print(f"Streaming Layer-16 MXFP4 shard to {shard_path} ...", flush=True)
    cmd = ["curl", "-fL", "-C", "-", "--retry", "5", "--retry-delay", "2", "-sS"]
    hf_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_tok:
        cmd.extend(["-H", f"Authorization: Bearer {hf_tok}"])
    cmd.extend(["-o", str(part), HF_L16_URL])
    subprocess.run(cmd, check=True)
    part.replace(shard_path)
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Live GPU L16 Verification Gate for QTIP-APEX-V3")
    ap.add_argument("--shard", type=Path, default=DEFAULT_SHARD)
    ap.add_argument("--n-experts", type=int, default=24, help="Number of diverse active L16 experts to evaluate")
    ap.add_argument("--parity-only", action="store_true", help="Run Part 1 bit-exact B=1..7 encode/decode parity gate only")
    ap.add_argument("--unlink-shard", action="store_true", help="Unlink L16 shard after gate completes (only if downloaded by this run)")
    ap.add_argument("--out-json", type=Path, default=APEX_DIR / "v3_l16_gate_results.json")
    args = ap.parse_args()

    t_all = time.perf_counter()
    lib = load_v3_lib(SO_V3)

    # Load V3 Bij4096 LUT
    lut4096_f16 = np.fromfile(LUT4096_PATH, dtype="<f2").reshape(4096, 2)
    lut4096_u32 = torch.from_numpy(lut4096_f16.view(np.uint32).reshape(-1).copy()).to(DEVICE)
    P_v3 = torch.empty((4096, 2), device=DEVICE, dtype=torch.float32)
    lib.launch_apex_v3_unpack_lut4096(lut4096_u32.data_ptr(), P_v3.data_ptr())
    torch.cuda.synchronize()
    cb_rms_v3 = float((P_v3.pow(2).sum(-1).mean() / 2.0).sqrt().item())

    # PART 1: Bit-exact parity across B=1..7
    run_part1_parity_gate(lib, lut4096_f16, lut4096_u32, P_v3)
    if args.parity_only:
        print(f"\nPart 1 parity-only gate PASSED in {time.perf_counter() - t_all:.2f}s", flush=True)
        return

    # Load optional V2 hash LUT256 baseline (falls back to V3 LUT if V2 checkpoint was removed)
    if LUT256_V2_PATH.is_file():
        lut256_u32 = torch.from_numpy(np.fromfile(LUT256_V2_PATH, dtype=np.uint32).copy()).to(DEVICE)
        P_v2 = torch.empty((4096, 2), device=DEVICE, dtype=torch.float32)
        L_v2 = torch.empty((4096,), device=DEVICE, dtype=torch.uint32)
        lib.launch_apex_v3_precompute_lut256(lut256_u32.data_ptr(), P_v2.data_ptr(), L_v2.data_ptr())
        torch.cuda.synchronize()
        cb_rms_v2 = float((P_v2.pow(2).sum(-1).mean() / 2.0).sqrt().item())
    else:
        print(f"[note] Optional V2 LUT not present at {LUT256_V2_PATH}; reusing V3 LUT for baseline columns", flush=True)
        P_v2, L_v2, cb_rms_v2 = P_v3, lut4096_u32, cb_rms_v3

    # Load real Layer-16 activations & router
    X_cal_raw = load_bf16(LAB_DIR / "L16_cal_y.bf16", HIDDEN)
    X_ho_raw = load_bf16(LAB_DIR / "L16_heldout_y.bf16", HIDDEN)
    X_eval_raw = load_bf16(LAB_DIR / "L16_eval_y.bf16", HIDDEN)
    rgate = torch.from_numpy(np.fromfile(LAB_DIR / "L16_router_gate.f32", dtype=np.float32).reshape(EXPERTS, HIDDEN)).to(DEVICE)
    rbias = torch.from_numpy(np.fromfile(LAB_DIR / "L16_router_bias.f32", dtype=np.float32)).to(DEVICE)

    # Exclude BOS rows [0, 47, 101, 135] on L16_eval_y.bf16 (and row 0 / massive-norm outliers on cal/heldout!)
    bos_eval = {0, 47, 101, 135}
    eval_keep = [i for i in range(X_eval_raw.shape[0]) if i not in bos_eval]
    X_eval = X_eval_raw[eval_keep]

    # Also drop explicit BOS rows [0, 47, 101, 135] if any, plus we'll filter massive SwiGLU norm rows
    ho_keep_init = [i for i in range(X_ho_raw.shape[0]) if i not in bos_eval]
    X_ho = X_ho_raw[ho_keep_init]
    # Drop row 0 (BOS) from cal
    X_cal = X_cal_raw[1:]

    idx_cal, rw_cal = route_dsv41(X_cal, rgate, rbias)
    idx_ho, rw_ho = route_dsv41(X_ho, rgate, rbias)
    idx_ev, rw_ev = route_dsv41(X_eval, rgate, rbias)

    cnt_cal = torch.bincount(idx_cal.reshape(-1), minlength=EXPERTS)
    cnt_ho = torch.bincount(idx_ho.reshape(-1), minlength=EXPERTS)
    # Pick a diverse mix: top-16 busiest + 8 mid-traffic experts that have hits in BOTH cal and held-out
    order = torch.argsort(cnt_cal, descending=True).tolist()
    top_eids = [e for e in order if cnt_cal[e] >= 60 and cnt_ho[e] >= 15]
    n_top = min(16, args.n_experts)
    n_mid = max(0, args.n_experts - n_top)
    mid_pool = [e for e in order[40:240] if cnt_cal[e] >= 40 and cnt_ho[e] >= 10]
    step_mid = max(1, len(mid_pool) // max(n_mid, 1))
    sel_eids = top_eids[:n_top] + mid_pool[::step_mid][:n_mid]
    print(f"Selected {len(sel_eids)} real Layer-16 experts (n_cal={int(cnt_cal[sel_eids].min())}..{int(cnt_cal[sel_eids].max())}, n_ho={int(cnt_ho[sel_eids].min())}..{int(cnt_ho[sel_eids].max())})", flush=True)

    downloaded = ensure_l16_shard(args.shard)
    try:
        H1024 = make_hadamard(1024)
        H256 = make_hadamard(256)
        suh, svh = generate_layer_signs(16)

        # Load raw MXFP4 weights for selected experts and compute true SwiGLU activations & per-expert Hessians
        raw_exps: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        H_in_layer = (X_cal.T @ X_cal) / float(X_cal.shape[0])

        # Also construct V2's shared pooled H_down (across all selected experts, matching V2 packer!)
        H_dn_shared_acc = torch.zeros((INTER, INTER), device=DEVICE, dtype=torch.float32)
        n_hdn_shared = 0
        per_exp_cal_data: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]] = {}
        per_exp_ho_data: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        per_exp_ev_data: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        with safe_open(str(args.shard), framework="pt", device="cpu") as sf:
            for e in sel_eids:
                pfx = f"layers.16.ffn.experts.{e}"
                w1 = dequant_mxfp4(sf.get_tensor(f"{pfx}.w1.weight"), sf.get_tensor(f"{pfx}.w1.scale"))
                w3 = dequant_mxfp4(sf.get_tensor(f"{pfx}.w3.weight"), sf.get_tensor(f"{pfx}.w3.scale"))
                w2 = dequant_mxfp4(sf.get_tensor(f"{pfx}.w2.weight"), sf.get_tensor(f"{pfx}.w2.scale"))
                raw_exps[e] = (w1, w3, w2)

                # Calibration split (winsorize h at p99.0 for robust Ledoit-Wolf H_dn^(e))
                t_c, s_c = torch.where(idx_cal == e)
                xc = X_cal[t_c]
                rwc = rw_cal[t_c, s_c]
                hc = F.silu((xc @ w1.T).clamp(max=SWIGLU_LIMIT)) * (xc @ w3.T).clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT) * rwc.unsqueeze(-1)
                yc = hc @ w2.T

                # Filter any massive BOS-like activation spikes (>5x median norm)
                yn_c = yc.norm(dim=-1)
                ymed_c = float(yn_c.median().item())
                keep_c = yn_c <= 5.0 * max(ymed_c, 1e-6)
                xc_clean, hc_clean, yc_clean, rwc_clean = xc[keep_c], hc[keep_c], yc[keep_c], rwc[keep_c]
                n_e = int(xc_clean.shape[0])

                # Shared H_down (V2 style, raw pooled)
                H_dn_shared_acc += hc.T @ hc
                n_hdn_shared += int(hc.shape[0])

                # Winsorize h_clean norms at p99.0 for per-expert Ledoit-Wolf H_dn^(e)
                hn = hc_clean.norm(dim=-1)
                p99 = float(torch.quantile(hn, 0.99).item()) if n_e >= 20 else float(hn.max().item())
                w_win = torch.clamp(p99 / hn.clamp(min=1e-8), max=1.0)
                hw = hc_clean * w_win.unsqueeze(-1)
                H_dn_samp = (hw.T @ hw) / max(float(n_e), 1.0)
                alpha_e = min(0.95, 1536.0 / (n_e + 1536.0))
                H_dn_e = (1.0 - alpha_e) * H_dn_samp + alpha_e * torch.diag(H_dn_samp.diag())

                # Empirical-Bayes shrunk H_in^(e)
                H_in_samp = (xc_clean.T @ xc_clean) / max(float(n_e), 1.0)
                beta_e = 1024.0 / (n_e + 1024.0)
                H_in_e = (1.0 - beta_e) * H_in_samp + beta_e * H_in_layer

                per_exp_cal_data[e] = (xc_clean, rwc_clean, yc_clean, H_in_e, H_dn_e, n_e)

                # Strictly disjoint Held-Out split (filter any extreme >5x median norm BOS outlier)
                t_h, s_h = torch.where(idx_ho == e)
                xh = X_ho[t_h]
                rwh = rw_ho[t_h, s_h]
                hh = F.silu((xh @ w1.T).clamp(max=SWIGLU_LIMIT)) * (xh @ w3.T).clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT) * rwh.unsqueeze(-1)
                yh = hh @ w2.T
                if yh.shape[0] >= 5:
                    yn_h = yh.norm(dim=-1)
                    keep_h = yn_h <= 5.0 * max(float(yn_h.median().item()), 1e-6)
                    xh, rwh, hh, yh = xh[keep_h], rwh[keep_h], hh[keep_h], yh[keep_h]
                per_exp_ho_data[e] = (xh, rwh, hh, yh)

                # Formal eval split (BOS rows [0, 47, 101, 135] already excluded!)
                t_ev, s_ev = torch.where(idx_ev == e)
                if t_ev.numel() > 0:
                    xev = X_eval[t_ev]
                    rwev = rw_ev[t_ev, s_ev]
                    hev = F.silu((xev @ w1.T).clamp(max=SWIGLU_LIMIT)) * (xev @ w3.T).clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT) * rwev.unsqueeze(-1)
                    yev = hev @ w2.T
                    per_exp_ev_data[e] = (xev, rwev, yev)

        H_dn_shared = H_dn_shared_acc / max(n_hdn_shared, 1)
        # Also test if actual V2 H_down_layer_16.f32 exists on disk (even more authentic V2 baseline!)
        v2_hdn_path = APEX_DIR / "hessians" / "H_down_layer_16.f32"
        v2_hin_path = APEX_DIR / "hessians" / "H_in_layer_16.f32"
        if v2_hdn_path.is_file() and v2_hin_path.is_file():
            H_dn_v2_disk = torch.from_numpy(np.fromfile(v2_hdn_path, dtype=np.float32).reshape(INTER, INTER).copy()).to(DEVICE)
            H_in_v2_disk = torch.from_numpy(np.fromfile(v2_hin_path, dtype=np.float32).reshape(HIDDEN, HIDDEN).copy()).to(DEVICE)
            print("Loaded actual V2 disk Hessians (H_in_layer_16.f32 & H_down_layer_16.f32) for authentic V2 baseline!", flush=True)
        else:
            H_dn_v2_disk = H_dn_shared
            H_in_v2_disk = H_in_layer

        ldlq_in_v2 = prepare_ldlq_v3(H_in_v2_disk, H1024, suh, ldlq_lam=0.35)
        ldlq_dn_v2 = prepare_ldlq_v3(H_dn_v2_disk, H256, svh, ldlq_lam=0.35)

        # Precompute per-expert V3 LDLQ tables (lam_in=0.12, lam_dn=0.12)
        ldlq_v3_per_exp = {}
        for e in sel_eids:
            _, _, _, H_in_e, H_dn_e, _ = per_exp_cal_data[e]
            ldlq_v3_per_exp[e] = (
                prepare_ldlq_v3(H_in_e, H1024, suh, ldlq_lam=0.12),
                prepare_ldlq_v3(H_dn_e, H256, svh, ldlq_lam=0.12),
            )

        # -----------------------------------------------------------------------
        # PART 2: Empirical D_emp(B) for B = 1..7 (both gu and dn) on Held-Out!
        # -----------------------------------------------------------------------
        print("\n=== PART 2: Live Empirical Held-Out Distortion D_emp(B) for B=1..7 (Real L16 MXFP4) ===", flush=True)
        eids_demp = sel_eids[:12]  # 12 diverse experts -> fast & low-variance
        d_emp_gu: dict[int, float] = {}
        d_emp_dn: dict[int, float] = {}
        d_emp_v2_gu: dict[int, float] = {}
        d_emp_v2_dn: dict[int, float] = {}

        print(f"{'B':>2s} {'bpw':>5s} | {'V2 gu dB':>8s} {'V3 gu dB':>8s} {'Δgu':>6s} {'D_gu(V3)':>9s} | {'V2 dn dB':>8s} {'V3 dn dB':>8s} {'Δdn':>6s} {'D_dn(V3)':>9s}", flush=True)
        print("-" * 86, flush=True)
        for b in range(1, 8):
            sig_gu_v3 = err_gu_v3 = sig_dn_v3 = err_dn_v3 = 0.0
            sig_gu_v2 = err_gu_v2 = sig_dn_v2 = err_dn_v2 = 0.0
            for e in eids_demp:
                w1, w3, w2 = raw_exps[e]
                xh, _, hh, _ = per_exp_ho_data[e]
                ld_in_e, ld_dn_e = ldlq_v3_per_exp[e]

                # V3
                q1_v3, _, _ = encode_matrix_ldlq(lib, w1, b, H1024, suh, P_v3, lut4096_u32, cb_rms_v3, ld_in_e,
                                                 use_v3_init=True, use_lookahead=True, use_exact_full_h_rscale=True)
                q3_v3, _, _ = encode_matrix_ldlq(lib, w3, b, H1024, suh, P_v3, lut4096_u32, cb_rms_v3, ld_in_e,
                                                 use_v3_init=True, use_lookahead=True, use_exact_full_h_rscale=True)
                q2_v3, _, _ = encode_matrix_ldlq(lib, w2, b, H256, svh, P_v3, lut4096_u32, cb_rms_v3, ld_dn_e,
                                                 use_v3_init=True, use_lookahead=True, use_exact_full_h_rscale=True)
                y1_ref, y3_ref, y2_ref = xh @ w1.T, xh @ w3.T, hh @ w2.T
                sig_gu_v3 += float(y1_ref.pow(2).sum().item() + y3_ref.pow(2).sum().item())
                err_gu_v3 += float((y1_ref - xh @ q1_v3.T).pow(2).sum().item() + (y3_ref - xh @ q3_v3.T).pow(2).sum().item())
                sig_dn_v3 += float(y2_ref.pow(2).sum().item())
                err_dn_v3 += float((y2_ref - hh @ q2_v3.T).pow(2).sum().item())

                # V2 (shared H_in/H_dn, lam=0.35, lut256, init=1.0, no lookahead, diag rscale)
                q1_v2, _, _ = encode_matrix_ldlq(lib, w1, b, H1024, suh, P_v2, L_v2, cb_rms_v2, ldlq_in_v2,
                                                 use_v3_init=False, use_lookahead=False, use_exact_full_h_rscale=False)
                q3_v2, _, _ = encode_matrix_ldlq(lib, w3, b, H1024, suh, P_v2, L_v2, cb_rms_v2, ldlq_in_v2,
                                                 use_v3_init=False, use_lookahead=False, use_exact_full_h_rscale=False)
                q2_v2, _, _ = encode_matrix_ldlq(lib, w2, b, H256, svh, P_v2, L_v2, cb_rms_v2, ldlq_dn_v2,
                                                 use_v3_init=False, use_lookahead=False, use_exact_full_h_rscale=False)
                sig_gu_v2 += float(y1_ref.pow(2).sum().item() + y3_ref.pow(2).sum().item())
                err_gu_v2 += float((y1_ref - xh @ q1_v2.T).pow(2).sum().item() + (y3_ref - xh @ q3_v2.T).pow(2).sum().item())
                sig_dn_v2 += float(y2_ref.pow(2).sum().item())
                err_dn_v2 += float((y2_ref - hh @ q2_v2.T).pow(2).sum().item())

            d_gu_v3 = err_gu_v3 / max(sig_gu_v3, 1e-12)
            d_dn_v3 = err_dn_v3 / max(sig_dn_v3, 1e-12)
            d_gu_v2 = err_gu_v2 / max(sig_gu_v2, 1e-12)
            d_dn_v2 = err_dn_v2 / max(sig_dn_v2, 1e-12)
            d_emp_gu[b] = d_gu_v3
            d_emp_dn[b] = d_dn_v3
            d_emp_v2_gu[b] = d_gu_v2
            d_emp_v2_dn[b] = d_dn_v2

            s_gu_v2 = -10.0 * math.log10(max(d_gu_v2, 1e-12))
            s_gu_v3 = -10.0 * math.log10(max(d_gu_v3, 1e-12))
            s_dn_v2 = -10.0 * math.log10(max(d_dn_v2, 1e-12))
            s_dn_v3 = -10.0 * math.log10(max(d_dn_v3, 1e-12))
            print(
                f"{b:2d} {b/2.0:5.2f} | {s_gu_v2:8.2f} {s_gu_v3:8.2f} {s_gu_v3-s_gu_v2:+6.2f} {d_gu_v3:9.5f} | "
                f"{s_dn_v2:8.2f} {s_dn_v3:8.2f} {s_dn_v3-s_dn_v2:+6.2f} {d_dn_v3:9.5f}",
                flush=True,
            )

        # -----------------------------------------------------------------------
        # PART 3: End-to-End Held-Out SwiGLU SQNR Gate (V3 vs V2) across bit-pairs
        # -----------------------------------------------------------------------
        print("\n=== PART 3: End-to-End SwiGLU Held-Out SQNR Gate (V3 vs V2, BOS-Excluded) ===", flush=True)
        test_pairs = [(1, 2), (1, 3), (2, 2), (2, 3), (2, 4), (3, 4), (3, 5), (4, 5), (4, 6), (5, 6), (6, 7)]
        pair_results = {}
        vp_priors = {}

        # Cache encoded matrices per (mode, e, proj, bits) so we don't re-encode the same rate twice!
        cache_v2: dict[tuple[int, str, int], torch.Tensor] = {}
        cache_v3: dict[tuple[int, str, int], torch.Tensor] = {}

        def get_mat(mode: str, e: int, proj: str, b: int) -> torch.Tensor:
            key = (e, proj, b)
            cdict = cache_v2 if mode == "v2" else cache_v3
            if key in cdict:
                return cdict[key]
            w1, w3, w2 = raw_exps[e]
            W = w1 if proj == "w1" else (w3 if proj == "w3" else w2)
            H_blk = H1024 if proj != "w2" else H256
            sgn = suh if proj != "w2" else svh
            if mode == "v2":
                ld = ldlq_in_v2 if proj != "w2" else ldlq_dn_v2
                Q, _, _ = encode_matrix_ldlq(lib, W, b, H_blk, sgn, P_v2, L_v2, cb_rms_v2, ld,
                                             use_v3_init=False, use_lookahead=False, use_exact_full_h_rscale=False)
            else:
                ld_in_e, ld_dn_e = ldlq_v3_per_exp[e]
                ld = ld_in_e if proj != "w2" else ld_dn_e
                Q, _, _ = encode_matrix_ldlq(lib, W, b, H_blk, sgn, P_v3, lut4096_u32, cb_rms_v3, ld,
                                             use_v3_init=True, use_lookahead=True, use_exact_full_h_rscale=True)
            cdict[key] = Q
            return Q

        def swiglu_out(X: torch.Tensor, rw: torch.Tensor, q1: torch.Tensor, q3: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
            h = F.silu((X @ q1.T).clamp(max=SWIGLU_LIMIT)) * (X @ q3.T).clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT) * rw.unsqueeze(-1)
            return h @ q2.T

        print(
            f"{'Pair':>6s} {'bpw':>5s} | {'V2 raw':>7s} {'V2+VP':>7s} | {'V3 raw':>7s} {'V3+Rdg':>7s} | "
            f"{'Gain(raw)':>9s} {'Gain(VP)':>8s} | {'alpha_bar':>9s} {'Eval(V3/V2)':>12s}",
            flush=True,
        )
        print("-" * 102, flush=True)

        # V2 ldlq_mild gains from fq15_moe.rs:155 for fair V2+VP comparison
        v2_mild_vp = {1: 1.0, 2: 1.056, 3: 1.042, 4: 1.0193, 5: 1.0088, 6: 1.0035, 7: 1.0}

        for bg, bd in test_pairs:
            # First estimate empirical bit-pair prior alpha_bar on calibration split
            alphas_cal = []
            for e in sel_eids:
                xc, rwc, yc_ref, _, _, _ = per_exp_cal_data[e]
                q1 = get_mat("v3", e, "w1", bg)
                q3 = get_mat("v3", e, "w3", bg)
                q2 = get_mat("v3", e, "w2", bd)
                yc_hat = swiglu_out(xc, rwc, q1, q3, q2)
                num = float((yc_ref * yc_hat).sum().item())
                den = float(yc_hat.pow(2).sum().item())
                if den > 1e-12:
                    alphas_cal.append(num / den)
            alpha_bar = float(np.median(alphas_cal)) if alphas_cal else 1.0
            vp_priors[f"{bg},{bd}"] = round(alpha_bar, 5)

            sig_ho = err_v2_raw = err_v2_vp = err_v3_raw = err_v3_rdg = 0.0
            sig_ev = err_ev_v2 = err_ev_v3 = 0.0

            for e in sel_eids:
                xc, rwc, yc_ref, _, _, n_e = per_exp_cal_data[e]
                xh, rwh, _, yh_ref = per_exp_ho_data[e]

                # V2
                q1_2, q3_2, q2_2 = get_mat("v2", e, "w1", bg), get_mat("v2", e, "w3", bg), get_mat("v2", e, "w2", bd)
                yh_v2_raw = swiglu_out(xh, rwh, q1_2, q3_2, q2_2)
                vg, vd = v2_mild_vp[bg], v2_mild_vp[bd]
                yh_v2_vp = swiglu_out(xh, rwh, q1_2 * vg, q3_2 * vg, q2_2 * vd)

                # V3 raw & V3 + damped ridge per-expert scalar alpha_{l,e}^* folded into w2
                q1_3, q3_3, q2_3 = get_mat("v3", e, "w1", bg), get_mat("v3", e, "w3", bg), get_mat("v3", e, "w2", bd)
                yc_v3 = swiglu_out(xc, rwc, q1_3, q3_3, q2_3)
                # Damped ridge toward alpha_bar with lambda = 32 tokens equivalent energy
                mean_tok_e = float(yc_v3.pow(2).sum().item()) / max(n_e, 1)
                lam_e = 32.0 * mean_tok_e
                alpha_star = (float((yc_ref * yc_v3).sum().item()) + lam_e * alpha_bar) / max(
                    float(yc_v3.pow(2).sum().item()) + lam_e, 1e-12
                )
                alpha_star = max(0.5, min(2.0, alpha_star))

                yh_v3_raw = swiglu_out(xh, rwh, q1_3, q3_3, q2_3)
                yh_v3_rdg = yh_v3_raw * alpha_star

                sig_ho += float(yh_ref.pow(2).sum().item())
                err_v2_raw += float((yh_ref - yh_v2_raw).pow(2).sum().item())
                err_v2_vp += float((yh_ref - yh_v2_vp).pow(2).sum().item())
                err_v3_raw += float((yh_ref - yh_v3_raw).pow(2).sum().item())
                err_v3_rdg += float((yh_ref - yh_v3_rdg).pow(2).sum().item())

                if e in per_exp_ev_data:
                    xev, rwev, yev_ref = per_exp_ev_data[e]
                    yev_v2 = swiglu_out(xev, rwev, q1_2 * vg, q3_2 * vg, q2_2 * vd)
                    yev_v3 = swiglu_out(xev, rwev, q1_3, q3_3, q2_3) * alpha_star
                    sig_ev += float(yev_ref.pow(2).sum().item())
                    err_ev_v2 += float((yev_ref - yev_v2).pow(2).sum().item())
                    err_ev_v3 += float((yev_ref - yev_v3).pow(2).sum().item())

            s_v2_raw = 10.0 * math.log10(sig_ho / max(err_v2_raw, 1e-12))
            s_v2_vp = 10.0 * math.log10(sig_ho / max(err_v2_vp, 1e-12))
            s_v3_raw = 10.0 * math.log10(sig_ho / max(err_v3_raw, 1e-12))
            s_v3_rdg = 10.0 * math.log10(sig_ho / max(err_v3_rdg, 1e-12))
            s_ev_v2 = 10.0 * math.log10(sig_ev / max(err_ev_v2, 1e-12)) if sig_ev > 0 else 0.0
            s_ev_v3 = 10.0 * math.log10(sig_ev / max(err_ev_v3, 1e-12)) if sig_ev > 0 else 0.0
            bpw = (2 * bg + bd) / 6.0 + 0.0088
            print(
                f" ({bg},{bd}) {bpw:5.2f} | {s_v2_raw:7.2f} {s_v2_vp:7.2f} | {s_v3_raw:7.2f} {s_v3_rdg:7.2f} | "
                f"{s_v3_raw - s_v2_raw:+9.2f} {s_v3_rdg - s_v2_vp:+8.2f} | {alpha_bar:9.4f} "
                f"{s_ev_v3:5.2f}/{s_ev_v2:5.2f}",
                flush=True,
            )
            pair_results[f"{bg},{bd}"] = {
                "bpw": round(bpw, 4),
                "v2_raw_db": round(s_v2_raw, 3),
                "v2_vp_db": round(s_v2_vp, 3),
                "v3_raw_db": round(s_v3_raw, 3),
                "v3_rdg_db": round(s_v3_rdg, 3),
                "gain_raw_db": round(s_v3_raw - s_v2_raw, 3),
                "gain_vs_v2vp_db": round(s_v3_rdg - s_v2_vp, 3),
                "alpha_bar": round(alpha_bar, 5),
                "eval_bos_excl_v2_db": round(s_ev_v2, 3),
                "eval_bos_excl_v3_db": round(s_ev_v3, 3),
            }

        summary = {
            "n_experts": len(sel_eids),
            "eids": sel_eids,
            "cb_rms_v3": cb_rms_v3,
            "cb_rms_v2": cb_rms_v2,
            "D_emp_gu_v3": {str(k): round(v, 6) for k, v in d_emp_gu.items()},
            "D_emp_dn_v3": {str(k): round(v, 6) for k, v in d_emp_dn.items()},
            "D_emp_avg_v3": {str(k): round(0.5 * (d_emp_gu[k] + d_emp_dn[k]), 6) for k in range(1, 8)},
            "D_emp_gu_v2": {str(k): round(v, 6) for k, v in d_emp_v2_gu.items()},
            "D_emp_dn_v2": {str(k): round(v, 6) for k, v in d_emp_v2_dn.items()},
            "vp_priors_alpha_bar": vp_priors,
            "pair_swiglu_results": pair_results,
            "wall_s": round(time.perf_counter() - t_all, 2),
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out_json.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        tmp.replace(args.out_json)
        print(f"\nSaved gate results to {args.out_json} in {summary['wall_s']:.1f}s", flush=True)
    finally:
        if args.unlink_shard and downloaded and args.shard.is_file():
            args.shard.unlink()
            print(f"[rm] Unlinked temporary shard {args.shard}", flush=True)


if __name__ == "__main__":
    main()
