#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""
Resumable, streaming, disk-safe GPU packer for `QTIP-APEX-V3` (`QTIPA002`, `0%` pruning,
`384/384` experts, `B in {1..7}`, zero-collision `Bij4096` LUT, per-expert Ledoit-Wolf
`H_dn^(e)` & empirical-Bayes `H_in^(e)`, exact full-H `row_scale`, and SwiGLU per-expert
damped ridge VP baked into `w2` `rscale` with `QTIPA_FLAG_VP_BAKED = 0x8`).

Features:
  - Streams raw MXFP4 shards from HF `deepseek-ai/DeepSeek-V4.1-Flash-1214` (prefetch at most
    1 shard ahead, immediate unlink after packing, peak ~13.8 GiB disk, 18 GiB safety floor).
  - Reads BOS-excluded `X_cal_layer_XX.fp8` (+ `.scale.f32`) + `router_topk_layer_XX.bin`
    (dumped by `dsv41_collect_hessians --dump-x-cal`; also supports `.bf16` + on-the-fly GPU
    router replay fallback for single-layer testing).
  - Computes on-the-fly per-expert Ledoit-Wolf diagonal-shrunk `H_dn^(e)`
    (`alpha_e = min(0.95, 1536 / (n_e + 1536))`, `lam_dn = 0.12`, p99-winsorized `h`)
    and empirical-Bayes shrunk `H_in^(e)` (`beta_e = 1024 / (n_e + 1024)`, `lam_in = 0.12`).
  - Packs coalesced `QTIPA002` `PlaneU64V2` (`[N/32, K/128, B, 32]` of `uint2`) directly via
    `/tmp/dsv41_apex/libqtip_apex_v3_enc.so` (`B=1..7`, 16-pair lookahead, 16-pair FP16 renorm,
    scale-consistent `init_row_sc`, exact full-H `row_scale = (w H q^T) / (q H q^T)`).
  - Bakes Agent 2 Breakthrough #1 directly during packing (0 extra bytes, 0 extra decode time):
    fits BOS-excluded SwiGLU damped ridge scalar `alpha_{l,e}^*` (shrunk toward empirical
    bit-pair prior `alpha_bar(b_gu, b_dn)` with `lambda = 32`), folds it into `w2`'s FP32
    `rscale`, and sets `QTIPA_FLAG_VP_BAKED = 0x8` (fallback to `alpha_bar` on 0-hit experts
    or `--vp-only-fallback`).
  - Copies `qtip_lut4096_f16.bin` into `<out-dir>/fq15-k384/` and symlinks untouched dense,
    vision, tokenizer, and MTP files cleanly from `72G-V2` (ZERO modification of `72G-V2`!).
  - Supports `--resume` (default skip valid verified layers unless `--force`) and `--layers 16`.
"""

import argparse
import ctypes
import json
import math
import os
import shutil
import struct
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

NUM_LAYERS = 40
NUM_EXPERTS = 384
HIDDEN = 5120
INTER = 2304
H_BLOCKS = HIDDEN // 128  # 40
I_BLOCKS = INTER // 128   # 18
TOP_K = 6
ROUTE_SCALE = 1.5
SWIGLU_LIMIT = 10.0

QTIPA2_MAGIC = b"QTIPA002"
QTIPA_FLAG_HAS_SUH = 0x1
QTIPA_FLAG_HAS_SVH = 0x2
QTIPA_FLAG_VP_BAKED = 0x8
QTIPA_FLAG_HAD_1024_256 = 0x10
QTIPA_V3_FLAGS = QTIPA_FLAG_HAS_SUH | QTIPA_FLAG_HAS_SVH | QTIPA_FLAG_VP_BAKED | QTIPA_FLAG_HAD_1024_256

HEADER_BYTES = 6192
SUH_BYTES = HIDDEN // 8  # 640
SVH_BYTES = INTER // 8   # 288
PAYLOAD_OFFSET = HEADER_BYTES + SUH_BYTES + SVH_BYTES  # 7120 (% 16 == 0)

HF_REPO_BASE = "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/main"
SCRIPT_DIR = Path(__file__).resolve().parent
APEX_DIR = Path(os.environ.get("QTIP_APEX_WORK_DIR", "/tmp/dsv41_apex"))
MODEL_ROOT = Path(os.environ.get("FLUX_MODELS_ROOT", "./models"))
SO_V3_PATH = APEX_DIR / "libqtip_apex_v3_enc.so"
CU_V3_PATH = SCRIPT_DIR / "qtip_apex_v3_enc.cu"
DEFAULT_LUT4096 = APEX_DIR / "qtip_lut4096_f16.bin"
DEFAULT_SRC_MODEL = MODEL_ROOT / "DeepSeek-V4.1-Flash-1214-FP8"
DEFAULT_OUT_MODEL = MODEL_ROOT / "DeepSeek-V4.1-Flash-1214-QTIP-APEX-82G-V3"
DEFAULT_ALLOC = APEX_DIR / "apex_v3_allocation_82g.json"
DEFAULT_XCAL_DIR = APEX_DIR / "xcal_v3"
DEFAULT_DL_DIR = APEX_DIR / "dl_shards"

# Live-measured empirical D_emp(B) from verify_v3_l16_gate.py (used for scale-consistent init_row_sc)
D_EMP_GU = {1: 0.32226, 2: 0.14879, 3: 0.07262, 4: 0.03669, 5: 0.01890, 6: 0.00988, 7: 0.00530}
D_EMP_DN = {1: 0.48816, 2: 0.24382, 3: 0.12368, 4: 0.06375, 5: 0.03304, 6: 0.01744, 7: 0.00939}

# Live-measured empirical SwiGLU composite amplitude priors alpha_bar(b_gu, b_dn) from verify_v3_l16_gate.py
DEFAULT_VP_PRIORS: dict[tuple[int, int], float] = {
    (1, 1): 1.2000,
    (1, 2): 1.1580,
    (1, 3): 1.1277,
    (2, 2): 1.0658,
    (2, 3): 1.0430,
    (2, 4): 1.0335,
    (3, 3): 1.0220,
    (3, 4): 1.0150,
    (3, 5): 1.0112,
    (4, 4): 1.0080,
    (4, 5): 1.0057,
    (4, 6): 1.0046,
    (5, 6): 1.0012,
    (6, 7): 0.9998,
}


def mat_bytes(rows: int, cols: int, bits: int) -> int:
    return rows * (cols // 128) * 8 * bits + rows * 4


def expert_bytes(b_gu: int, b_dn: int) -> int:
    return 2 * mat_bytes(INTER, HIDDEN, b_gu) + mat_bytes(HIDDEN, INTER, b_dn)


def generate_layer_signs(layer: int) -> tuple[np.ndarray, np.ndarray]:
    rng_u = np.random.Generator(np.random.PCG64(0x415045580000 + layer * 2 + 0))
    rng_v = np.random.Generator(np.random.PCG64(0x415045580000 + layer * 2 + 1))
    suh = np.where(rng_u.integers(0, 2, size=HIDDEN, dtype=np.uint8) == 1, -1.0, 1.0).astype(np.float32)
    svh = np.where(rng_v.integers(0, 2, size=INTER, dtype=np.uint8) == 1, -1.0, 1.0).astype(np.float32)
    return suh, svh


def pack_sign_bits(signs_f32: np.ndarray) -> bytes:
    neg_bits = (signs_f32 < 0.0).astype(np.uint8)
    return np.packbits(neg_bits, bitorder="little").tobytes()


def build_qtipa2_header(
    b_gu_list: list[int],
    b_dn_list: list[int],
    suh: np.ndarray,
    svh: np.ndarray,
    flags: int = QTIPA_V3_FLAGS,
) -> tuple[bytes, list[int], int]:
    """Build exact 7,120-byte QTIPA002 header + suh_bits + svh_bits (B in 1..7)."""
    assert len(b_gu_list) == NUM_EXPERTS and len(b_dn_list) == NUM_EXPERTS
    offsets = [0]
    meta_chunks = []
    cur = 0
    for e in range(NUM_EXPERTS):
        bg = int(b_gu_list[e])
        bd = int(b_dn_list[e])
        assert 1 <= bg <= 7 and 1 <= bd <= 7, f"Invalid rates ({bg},{bd}) for E{e}"
        w2_off = 2 * mat_bytes(INTER, HIDDEN, bg)
        eb = w2_off + mat_bytes(HIDDEN, INTER, bd)
        assert cur % 16 == 0 and w2_off % 16 == 0 and eb % 16 == 0
        meta_chunks.append(struct.pack("<BBHI", bg, bd, 0, w2_off))
        cur += eb
        offsets.append(cur)

    hdr = bytearray()
    hdr += QTIPA2_MAGIC
    hdr += struct.pack("<IIIIQ", flags, NUM_EXPERTS, HIDDEN, INTER, PAYLOAD_OFFSET)
    hdr += struct.pack(f"<{NUM_EXPERTS + 1}Q", *offsets)
    hdr += b"".join(meta_chunks)
    hdr += b"\x00" * 8
    assert len(hdr) == HEADER_BYTES

    suh_b = pack_sign_bits(suh)
    svh_b = pack_sign_bits(svh)
    assert len(suh_b) == SUH_BYTES and len(svh_b) == SVH_BYTES
    hdr += suh_b + svh_b
    assert len(hdr) == PAYLOAD_OFFSET
    return bytes(hdr), offsets, cur


def verify_qtipa2_file(path: Path, expected_flags: int = QTIPA_V3_FLAGS) -> bool:
    """Fast structural integrity check for QTIPA002 V3 resumability."""
    if not path.is_file():
        return False
    fsize = path.stat().st_size
    if fsize < PAYLOAD_OFFSET:
        return False
    with open(path, "rb") as f:
        hdr = f.read(PAYLOAD_OFFSET)
    if hdr[:8] != QTIPA2_MAGIC:
        return False
    flags, n_exp, hidden, inter, pay_off = struct.unpack("<IIIIQ", hdr[8:32])
    if (
        flags != expected_flags
        or n_exp != NUM_EXPERTS
        or hidden != HIDDEN
        or inter != INTER
        or pay_off != PAYLOAD_OFFSET
    ):
        return False
    offsets = struct.unpack(f"<{NUM_EXPERTS + 1}Q", hdr[32 : 32 + 8 * (NUM_EXPERTS + 1)])
    if offsets[0] != 0 or pay_off + offsets[NUM_EXPERTS] != fsize:
        return False
    for e in range(NUM_EXPERTS):
        bg, bd, pad, w2_off = struct.unpack_from("<BBHI", hdr, 3112 + e * 8)
        if pad != 0 or not (1 <= bg <= 7) or not (1 <= bd <= 7):
            return False
        exp_w2 = 2 * mat_bytes(INTER, HIDDEN, bg)
        exp_sz = exp_w2 + mat_bytes(HIDDEN, INTER, bd)
        if w2_off != exp_w2 or (offsets[e + 1] - offsets[e]) != exp_sz or (offsets[e] % 16) != 0:
            return False
    return True


def load_v3_encoder_lib(so_path: Path = SO_V3_PATH) -> ctypes.CDLL:
    if not so_path.is_file():
        so_path.parent.mkdir(parents=True, exist_ok=True)
        nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        tmp_so = so_path.with_suffix(".so.tmp")
        subprocess.run(
            [nvcc, "-O3", "-arch=sm_121a", "--shared", "-Xcompiler", "-fPIC", str(CU_V3_PATH), "-o", str(tmp_so)],
            check=True,
        )
        tmp_so.replace(so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.launch_apex_v3_unpack_lut4096.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.launch_apex_v3_blk128.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 14 + [ctypes.c_int] * 5
    lib.launch_apex_v3_row.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 7 + [ctypes.c_int] * 6
    lib.qtip_apex_v3_dequant_plane.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_int]
    return lib


class ApexV3GpuEncoder:
    def __init__(self, lut4096_path: Path, device: torch.device, so_path: Path = SO_V3_PATH):
        self.device = device
        self.lib = load_v3_encoder_lib(so_path)
        raw = lut4096_path.read_bytes()
        if len(raw) != 16384:
            raise ValueError(f"Expected 16384 bytes in {lut4096_path}, got {len(raw)}")
        lut_u32_np = np.frombuffer(raw, dtype=np.uint32).copy()
        self.lut4096_u32 = torch.from_numpy(lut_u32_np).to(device)
        self.P_st = torch.empty((4096, 2), device=device, dtype=torch.float32)
        self.lib.launch_apex_v3_unpack_lut4096(self.lut4096_u32.data_ptr(), self.P_st.data_ptr())
        torch.cuda.synchronize()
        self.cb_rms = float((self.P_st.pow(2).sum(-1).mean() / 2.0).sqrt().item())

        self.H1024 = self._make_hadamard(1024)
        self.H256 = self._make_hadamard(256)
        self.eye128_f32 = torch.eye(128, device=device, dtype=torch.float32)
        self.eye_h_f32 = torch.eye(HIDDEN, device=device, dtype=torch.float32)
        self.eye_i_f32 = torch.eye(INTER, device=device, dtype=torch.float32)
        self.eye128_f64 = torch.eye(128, device=device, dtype=torch.float64)
        self.eye_h_f64 = torch.eye(HIDDEN, device=device, dtype=torch.float64)
        self.eye_i_f64 = torch.eye(INTER, device=device, dtype=torch.float64)
        self.e2m1 = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            device=device,
            dtype=torch.float32,
        )
        self._bt_buf: torch.Tensor | None = None

    def _make_hadamard(self, n: int) -> torch.Tensor:
        H = torch.tensor([[1.0]], device=self.device, dtype=torch.float32)
        while H.shape[0] < n:
            H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
        return (H / math.sqrt(n)).contiguous()

    def dequant_mxfp4(self, w_i8: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
        u = w_i8.to(self.device, non_blocking=True).view(torch.uint8)
        vals = torch.stack(
            [self.e2m1[(u & 15).long()], self.e2m1[(u >> 4).long()]], dim=-1
        ).reshape(u.shape[0], u.shape[1] * 2)
        s = torch.pow(
            2.0, (sc.to(self.device, non_blocking=True).view(torch.uint8).int() - 127).float()
        ).repeat_interleave(32, dim=-1)
        return vals * s

    def rotate_1sided(self, M: torch.Tensor, H_blk: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
        bs = H_blk.shape[0]
        return ((M * signs.unsqueeze(0)).reshape(M.shape[0], -1, bs) @ H_blk).reshape_as(M).contiguous()

    def unrotate_1sided(self, Q: torch.Tensor, H_blk: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
        bs = H_blk.shape[0]
        return (Q.reshape(Q.shape[0], -1, bs) @ H_blk).reshape_as(Q) * signs.unsqueeze(0)

    def rotate_diag_hessian(self, diag_vec: torch.Tensor, H_blk: torch.Tensor) -> torch.Tensor:
        """Exact R diag(d) R^T for block-diagonal orthogonal Hadamard H_blk (signs^2 == 1!)."""
        bs = H_blk.shape[0]
        n = diag_vec.shape[0]
        nb = n // bs
        # Block b is H_blk @ diag(d_b) @ H_blk^T (H_blk symmetric)
        d_blk = diag_vec.reshape(nb, bs)
        # [nb, bs, bs]: (H_blk[None, :, :] * d_blk[:, None, :]) @ H_blk[None, :, :]
        blocks = torch.matmul(H_blk.unsqueeze(0) * d_blk.unsqueeze(1), H_blk.unsqueeze(0))
        out = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        for b in range(nb):
            s0, s1 = b * bs, (b + 1) * bs
            out[s0:s1, s0:s1] = blocks[b]
        return out

    def prepare_ldlq_from_hrot(
        self, H_rot: torch.Tensor, ldlq_lam: float
    ) -> tuple[list[torch.Tensor | None], list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
        """
        Compute Block-128 Damped LDLQ tables + damped H_rot directly from pre-rotated H_rot.
        Uses fast FP32 Cholesky (~9ms for 5120x5120, 12.8x faster than FP64 on GB10 with
        rel_err < 5e-6 at lam=0.12) and automatically falls back to FP64 if ill-conditioned.
        """
        K = H_rot.shape[0]
        H_sym = 0.5 * (H_rot + H_rot.T)
        mean_diag = max(float(H_sym.diag().mean().item()), 1e-12)
        eye32 = self.eye_h_f32 if K == HIDDEN else self.eye_i_f32
        H_damped32 = H_sym + (ldlq_lam * mean_diag) * eye32
        R = None
        use_f64 = False
        try:
            Lr32 = torch.linalg.cholesky(H_damped32.flip(0, 1))
            R = Lr32.flip(0, 1)
        except RuntimeError:
            use_f64 = True

        if use_f64 or R is None:
            H64 = H_sym.to(torch.float64)
            eye64 = self.eye_h_f64 if K == HIDDEN else self.eye_i_f64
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
            if Lr is None or H_damped64 is None:
                raise RuntimeError(f"Cholesky failed for K={K}")
            R = Lr.flip(0, 1)
            H_damped32 = H_damped64.to(torch.float32)

        n_blk = K // 128
        eye128 = self.eye128_f64 if R.dtype == torch.float64 else self.eye128_f32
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
        return F_list, cw_v_list, cw_g_list, H_damped32.contiguous()

    def encode_rotated_ldlq_plane(
        self,
        Wr: torch.Tensor,
        bits: int,
        ldlq_data,
        is_down: bool,
        return_q_unit: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """
        Encode rotated matrix Wr [N, K] into coalesced QTIPA002 PlaneU64V2 with:
          - 16-pair overlap lookahead across 128-block boundaries
          - Periodic 16-pair FP16 baseline subtraction
          - Scale-consistent init_row_sc = row_rms / cb_rms * sqrt(1 - D_emp(B))
          - Exact full-H row_scale = (w H q^T) / (q H q^T)
        Returns (packed_plane_u8 [N * n_blk * 8 * bits], row_scale [N], Q_unit [N, K]).
        """
        N, K = Wr.shape
        assert N % 32 == 0 and K % 128 == 0 and 1 <= bits <= 7
        n_blk = K // 128
        d_emp = D_EMP_DN[bits] if is_down else D_EMP_GU[bits]
        row_rms = Wr.pow(2).mean(dim=-1).sqrt().clamp(min=1e-8)
        init_row_sc = (row_rms / self.cb_rms * math.sqrt(1.0 - d_emp)).contiguous()

        packed = torch.empty((N * n_blk * 8 * bits,), device=self.device, dtype=torch.uint8)
        if ldlq_data is None:
            # Pure isotropic L2 path (used for 0-hit w2 fallback)
            wb = 4
            need = 512 * (wb * 64 + 16) * 256
            if self._bt_buf is None or self._bt_buf.numel() < need:
                self._bt_buf = torch.empty((need,), device=self.device, dtype=torch.uint8)
            row_scale = torch.empty((N,), device=self.device, dtype=torch.float32)
            Q_unit = torch.empty((N, K), device=self.device, dtype=torch.float32) if return_q_unit else None
            Wr_c = Wr.contiguous()
            self.lib.launch_apex_v3_row(
                bits, Wr_c.data_ptr(), init_row_sc.data_ptr(), self.P_st.data_ptr(),
                self._bt_buf.data_ptr(), packed.data_ptr(), row_scale.data_ptr(),
                Q_unit.data_ptr() if return_q_unit else 0,
                N, K, wb, 512, 16, 1,
            )
            return packed, row_scale, Q_unit

        F_list, cw_v_list, cw_g_list, H_rot_damped = ldlq_data
        cur_st = torch.zeros((N,), device=self.device, dtype=torch.int32)
        E_hist = torch.empty((N, K), device=self.device, dtype=torch.float32)
        Q_unit = torch.empty((N, K), device=self.device, dtype=torch.float32)
        qb_scaled = torch.empty((N, 128), device=self.device, dtype=torch.float32)
        qb_unit = torch.empty((N, 128), device=self.device, dtype=torch.float32)

        for b in range(n_blk):
            s0, s1 = b * 128, (b + 1) * 128
            w_orig_b = Wr[:, s0:s1].contiguous()
            if b > 0:
                w_tgt_b = (w_orig_b + E_hist[:, :s0] @ F_list[b]).contiguous()
            else:
                w_tgt_b = w_orig_b

            has_la = b + 1 < n_blk
            if has_la:
                w_la_b = Wr[:, s1 : s1 + 32]
                if b > 0:
                    w_la_b = w_la_b + E_hist[:, :s0] @ F_list[b + 1][:s0, :32]
                w_la_b = w_la_b.contiguous()
                cw_la_b = cw_v_list[b + 1][:32].contiguous()
                la_p = 16
            else:
                w_la_b = None
                cw_la_b = None
                la_p = 0

            self.lib.launch_apex_v3_blk128(
                bits,
                w_tgt_b.data_ptr(),
                w_orig_b.data_ptr(),
                w_la_b.data_ptr() if has_la else 0,
                cw_v_list[b].data_ptr(),
                cw_la_b.data_ptr() if has_la else 0,
                cw_g_list[b].data_ptr(),
                init_row_sc.data_ptr(),
                self.P_st.data_ptr(),
                cur_st.data_ptr(),
                packed.data_ptr(),
                0,
                0,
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

        # Exact full-H least-squares row_scale = (w H q^T) / (q H q^T)
        QH = Q_unit @ H_rot_damped
        num = (Wr * QH).sum(dim=-1)
        den = (Q_unit * QH).sum(dim=-1)
        row_scale = torch.where(
            den > 1e-12, (num / den.clamp(min=1e-12)).clamp(min=0.0), torch.zeros_like(num)
        ).contiguous()
        return packed, row_scale, (Q_unit if return_q_unit else None)


# ---------------------------------------------------------------------------
# Activation (X_cal_layer_XX.fp8 + .scale.f32) & Router Top-K Loader
# ---------------------------------------------------------------------------
def load_router_weights_cpu(src_model_dir: Path, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
    shard = src_model_dir / f"model-{layer + 3:05d}-of-00048.safetensors"
    with safe_open(str(shard), framework="pt", device="cpu") as sf:
        keys = set(sf.keys())
        w_key = f"layers.{layer}.ffn.gate.weight"
        b_key = (
            f"layers.{layer}.ffn.gate.bias"
            if f"layers.{layer}.ffn.gate.bias" in keys
            else f"layers.{layer}.ffn.gate.e_score_correction_bias"
        )
        gw = sf.get_tensor(w_key).float()
        gb = sf.get_tensor(b_key).float()
    return gw, gb


def route_dsv41_chunked(
    X_bf16: torch.Tensor, gw: torch.Tensor, gb: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    T = X_bf16.shape[0]
    gw_d = gw.to(device)
    gb_d = gb.to(device)
    idx_out = torch.empty((T, TOP_K), device=device, dtype=torch.int32)
    rw_out = torch.empty((T, TOP_K), device=device, dtype=torch.float32)
    bs = 4096
    for s0 in range(0, T, bs):
        s1 = min(s0 + bs, T)
        xb = X_bf16[s0:s1].to(device, dtype=torch.float32)
        logits = xb @ gw_d.T
        scores = torch.sqrt(F.softplus(logits).clamp(min=1e-12))
        sel = scores + gb_d.unsqueeze(0)
        _, idx = torch.topk(sel, TOP_K, dim=-1)
        w = scores.gather(1, idx)
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-20) * ROUTE_SCALE
        idx_out[s0:s1] = idx.to(torch.int32)
        rw_out[s0:s1] = w
    return idx_out, rw_out


def load_layer_xcal_and_routing(
    xcal_dir: Path,
    src_model_dir: Path,
    layer: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Loads BOS-excluded calibration inputs X_cal [T, 5120] (BF16 on GPU or pinned CPU if huge)
    and routing (route_idx [T, 6] int32, route_w [T, 6] float32 on GPU).
    Supports:
      1. `X_cal_layer_XX.fp8` + `X_cal_layer_XX.scale.f32` (or `.fp8.scale.f32`)
      2. `X_cal_layer_XX.bf16` fallback
      3. `router_topk_layer_XX.bin` (auto-detects interleaved (i32,f32), concat i32+f32,
         (u16,f32), or i32-only; falls back to exact GPU router replay if absent)
    """
    fp8_p = xcal_dir / f"X_cal_layer_{layer:02d}.fp8"
    bf16_p = xcal_dir / f"X_cal_layer_{layer:02d}.bf16"

    if fp8_p.is_file():
        scale_p = xcal_dir / f"X_cal_layer_{layer:02d}.scale.f32"
        if not scale_p.is_file():
            scale_p = xcal_dir / f"X_cal_layer_{layer:02d}.fp8.scale.f32"
        if not scale_p.is_file():
            raise FileNotFoundError(f"Missing scale file for {fp8_p}")
        raw_u8 = np.fromfile(fp8_p, dtype=np.uint8)
        assert raw_u8.size % HIDDEN == 0, f"Invalid fp8 size {raw_u8.size} in {fp8_p}"
        T = raw_u8.size // HIDDEN
        scales = np.fromfile(scale_p, dtype="<f4")
        assert scales.size == T, f"Scale count {scales.size} != T={T} in {scale_p}"
        # Dequantize in chunks to BF16 on GPU (64K x 5120 x 2B = 640 MiB, fast & tiny!)
        X_bf16 = torch.empty((T, HIDDEN), device=device, dtype=torch.bfloat16)
        raw_mat = raw_u8.reshape(T, HIDDEN)
        bs = 4096
        for s0 in range(0, T, bs):
            s1 = min(s0 + bs, T)
            u_t = torch.from_numpy(raw_mat[s0:s1]).to(device)
            sc_t = torch.from_numpy(scales[s0:s1]).to(device)
            x_f32 = u_t.view(torch.float8_e4m3fn).float() * sc_t.unsqueeze(-1)
            X_bf16[s0:s1] = x_f32.to(torch.bfloat16)
    elif bf16_p.is_file():
        raw_u16 = np.fromfile(bf16_p, dtype=np.uint16)
        assert raw_u16.size % HIDDEN == 0, f"Invalid bf16 size {raw_u16.size} in {bf16_p}"
        T = raw_u16.size // HIDDEN
        X_bf16 = torch.from_numpy(raw_u16.reshape(T, HIDDEN).view(np.int16).copy()).view(torch.bfloat16).to(device)
    else:
        raise FileNotFoundError(f"Missing X_cal_layer_{layer:02d}.fp8 (or .bf16) in {xcal_dir}")

    topk_p = xcal_dir / f"router_topk_layer_{layer:02d}.bin"
    if topk_p.is_file():
        fsize = topk_p.stat().st_size
        if fsize == T * TOP_K * 4:
            # Primary `dsv41-x-cal-v1` format from `dsv41_collect_hessians --dump-x-cal`:
            #   [T, 6] uint16 LE expert indices followed immediately by [T, 6] float16 LE weights!
            raw_bytes = topk_p.read_bytes()
            n_items = T * TOP_K
            idx_u16 = np.frombuffer(raw_bytes[: n_items * 2], dtype="<u2")
            w_f16 = np.frombuffer(raw_bytes[n_items * 2 :], dtype="<f2")
            if int(idx_u16.max()) < NUM_EXPERTS:
                idx_np = idx_u16.astype(np.int32).reshape(T, TOP_K)
                rw_np = w_f16.astype(np.float32).reshape(T, TOP_K)
                return X_bf16, torch.from_numpy(idx_np).to(device), torch.from_numpy(rw_np).to(device)
        elif fsize == T * TOP_K * 8:
            # Alternate format: concatenated [i32[T,6], f32[T,6]] or interleaved [(i32,f32) x T*6]
            raw_bytes = topk_p.read_bytes()
            cand_i32 = np.frombuffer(raw_bytes[: T * TOP_K * 4], dtype="<i4")
            if int(cand_i32.min()) >= 0 and int(cand_i32.max()) < NUM_EXPERTS:
                idx_np = cand_i32.reshape(T, TOP_K).copy()
                rw_np = np.frombuffer(raw_bytes[T * TOP_K * 4 :], dtype="<f4").reshape(T, TOP_K).copy()
            else:
                dt = np.dtype([("eid", "<i4"), ("rw", "<f4")])
                arr = np.frombuffer(raw_bytes, dtype=dt).reshape(T, TOP_K)
                idx_np = arr["eid"].copy()
                rw_np = arr["rw"].copy()
            return X_bf16, torch.from_numpy(idx_np).to(device), torch.from_numpy(rw_np).to(device)
        elif fsize == T * TOP_K * 6:
            raw_bytes = topk_p.read_bytes()
            cand_u16 = np.frombuffer(raw_bytes[: T * TOP_K * 2], dtype="<u2")
            if int(cand_u16.max()) < NUM_EXPERTS:
                idx_np = cand_u16.astype(np.int32).reshape(T, TOP_K)
                rw_np = np.frombuffer(raw_bytes[T * TOP_K * 2 :], dtype="<f4").reshape(T, TOP_K).copy()
            else:
                dt = np.dtype([("eid", "<u2"), ("rw", "<f4")])
                arr = np.frombuffer(raw_bytes, dtype=dt).reshape(T, TOP_K)
                idx_np = arr["eid"].astype(np.int32)
                rw_np = arr["rw"].copy()
            return X_bf16, torch.from_numpy(idx_np).to(device), torch.from_numpy(rw_np).to(device)

    # Fallback: exact GPU router replay using local dense shard's gate.weight & gate.bias
    gw, gb = load_router_weights_cpu(src_model_dir, layer)
    idx_t, rw_t = route_dsv41_chunked(X_bf16, gw, gb, device)
    return X_bf16, idx_t, rw_t


# ---------------------------------------------------------------------------
# Disk-safe Symlinking (NEVER touches 72G-V2!) & Streaming HF Shard Prefetch
# ---------------------------------------------------------------------------
def setup_output_model_dir(
    src_model_dir: Path, out_model_dir: Path, lut4096_path: Path, symlink_src: bool = True
) -> Path:
    fq_dir = out_model_dir / "fq15-k384"
    layers_dir = fq_dir / "layers"
    layers_dir.mkdir(parents=True, exist_ok=True)

    dst_lut = fq_dir / "qtip_lut4096_f16.bin"
    shutil.copy2(lut4096_path, dst_lut)
    assert dst_lut.stat().st_size == 16384

    if symlink_src:
        linked = 0
        for item in sorted(src_model_dir.iterdir()):
            if item.name == "fq15-k384":
                continue
            dst = out_model_dir / item.name
            if dst.exists() or dst.is_symlink():
                continue
            os.symlink(item.resolve(), dst)
            linked += 1
        # Symlink untouched MTP dir cleanly if present in src_model_dir
        src_mtp = src_model_dir / "fq15-k384" / "mtp"
        dst_mtp = fq_dir / "mtp"
        if src_mtp.exists() and not (dst_mtp.exists() or dst_mtp.is_symlink()):
            os.symlink(src_mtp.resolve(), dst_mtp)
            linked += 1
        print(
            f"[symlink] Symlinked {linked} untouched files/dirs from {src_model_dir} -> {out_model_dir} "
            f"(ZERO modification of source checkpoint!)",
            flush=True,
        )
    return layers_dir


def download_raw_shard(layer: int, dl_dir: Path, keep_existing: bool = False) -> tuple[Path, bool]:
    """Stream raw MXFP4 shard model-{layer+3:05d}-of-00048.safetensors from HF."""
    dl_dir.mkdir(parents=True, exist_ok=True)
    fname = f"model-{layer + 3:05d}-of-00048.safetensors"
    final_path = dl_dir / fname
    if final_path.is_file() and final_path.stat().st_size > 6_500_000_000:
        return final_path, (not keep_existing)

    free_gib = shutil.disk_usage(dl_dir).free / (1024 ** 3)
    if free_gib < 18.0:
        raise RuntimeError(f"Insufficient free disk space in {dl_dir}: {free_gib:.2f} GiB < 18.0 GiB")

    part_path = dl_dir / f"{fname}.part"
    url = f"{HF_REPO_BASE}/{fname}"
    cmd = [
        "curl", "-fL", "-C", "-", "--retry", "6", "--retry-delay", "3",
        "--connect-timeout", "30", "-sS", "-o", str(part_path),
    ]
    hf_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_tok:
        cmd.extend(["-H", f"Authorization: Bearer {hf_tok}"])
    cmd.append(url)
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True)
    part_path.replace(final_path)
    dt = time.perf_counter() - t0
    sz_gb = final_path.stat().st_size / (1024 ** 3)
    print(f"  [dl] L{layer:02d} {fname} ({sz_gb:.2f} GiB) in {dt:.1f}s ({sz_gb / max(dt, 1e-3) * 1024:.0f} MiB/s)", flush=True)
    return final_path, True


def _read_expert_cpu(sf, layer: int, e: int):
    pfx = f"layers.{layer}.ffn.experts.{e}"
    return (
        sf.get_tensor(f"{pfx}.w1.weight"),
        sf.get_tensor(f"{pfx}.w1.scale"),
        sf.get_tensor(f"{pfx}.w3.weight"),
        sf.get_tensor(f"{pfx}.w3.scale"),
        sf.get_tensor(f"{pfx}.w2.weight"),
        sf.get_tensor(f"{pfx}.w2.scale"),
    )


def pack_single_layer_v3(
    encoder: ApexV3GpuEncoder,
    layer: int,
    shard_path: Path,
    b_gu_list: list[int],
    b_dn_list: list[int],
    out_qtipa_path: Path,
    xcal_dir: Path,
    src_model_dir: Path,
    lam_in: float = 0.12,
    lam_dn: float = 0.12,
    vp_ridge_lam: float = 32.0,
    vp_priors: dict[tuple[int, int], float] = DEFAULT_VP_PRIORS,
    vp_only_fallback: bool = False,
    max_toks_per_exp: int = 8192,
) -> tuple[int, float, dict]:
    """
    Pack all 384 experts of `layer` into coalesced QTIPA002 (`PlaneU64V2`) atomically with:
      - On-the-fly per-expert Ledoit-Wolf diagonal-shrunk `H_dn^(e)` & empirical-Bayes `H_in^(e)`
      - Exact full-H `row_scale`
      - BOS-excluded SwiGLU damped ridge scalar `alpha_{l,e}^*` folded into `w2`'s `rscale`
        (`QTIPA_FLAG_VP_BAKED = 0x8`).
    """
    t0 = time.perf_counter()
    device = encoder.device
    suh_np, svh_np = generate_layer_signs(layer)
    suh = torch.from_numpy(suh_np).to(device)
    svh = torch.from_numpy(svh_np).to(device)

    # 1. Load BOS-excluded X_cal + routing and build fast CSR index per expert
    X_bf16, route_idx, route_w = load_layer_xcal_and_routing(xcal_dir, src_model_dir, layer, device)
    T = int(X_bf16.shape[0])

    # Precompute rotated layer-shared H_in_layer_rot ONCE in 4096-token chunks (< 30 ms!)
    H_in_layer_rot = torch.zeros((HIDDEN, HIDDEN), device=device, dtype=torch.float32)
    for s0 in range(0, T, 4096):
        s1 = min(s0 + 4096, T)
        xr = encoder.rotate_1sided(X_bf16[s0:s1].float(), encoder.H1024, suh)
        H_in_layer_rot.addmm_(xr.T, xr)
    H_in_layer_rot.div_(max(float(T), 1.0))

    # Build per-expert token lists via single GPU sort on flat picks
    flat_e = route_idx.reshape(-1)
    flat_tok = torch.arange(T, device=device, dtype=torch.int32).repeat_interleave(TOP_K)
    flat_rw = route_w.reshape(-1)
    valid = (flat_e >= 0) & (flat_e < NUM_EXPERTS)
    flat_e = flat_e[valid]
    flat_tok = flat_tok[valid]
    flat_rw = flat_rw[valid]
    order = torch.argsort(flat_e, stable=True)
    sorted_e = flat_e[order]
    sorted_tok = flat_tok[order]
    sorted_rw = flat_rw[order]
    counts = torch.bincount(sorted_e, minlength=NUM_EXPERTS).cpu().numpy()
    starts = np.zeros(NUM_EXPERTS + 1, dtype=np.int64)
    np.cumsum(counts, out=starts[1:])

    # Fallback layer-level LDLQ for any 0-hit expert
    ldlq_in_layer_fallback = encoder.prepare_ldlq_from_hrot(H_in_layer_rot, lam_in)

    hdr_bytes, offsets, payload_bytes = build_qtipa2_header(b_gu_list, b_dn_list, suh_np, svh_np, QTIPA_V3_FLAGS)
    tmp_path = out_qtipa_path.with_suffix(".qtipa.tmp")
    out_qtipa_path.parent.mkdir(parents=True, exist_ok=True)

    bytes_written = 0
    zero_hit_count = 0
    alpha_vals = []

    with open(tmp_path, "wb", buffering=16 * 1024 * 1024) as fout:
        fout.write(hdr_bytes)
        bytes_written += len(hdr_bytes)

        with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
            with ThreadPoolExecutor(max_workers=1) as io_pool:
                fut_cur = io_pool.submit(_read_expert_cpu, sf, layer, 0)
                for e in range(NUM_EXPERTS):
                    fut_next = io_pool.submit(_read_expert_cpu, sf, layer, e + 1) if e + 1 < NUM_EXPERTS else None
                    w1_w, w1_s, w3_w, w3_s, w2_w, w2_s = fut_cur.result()

                    bg = int(b_gu_list[e])
                    bd = int(b_dn_list[e])
                    alpha_prior = vp_priors.get((bg, bd), 1.0)

                    w1 = encoder.dequant_mxfp4(w1_w, w1_s)
                    w3 = encoder.dequant_mxfp4(w3_w, w3_s)
                    w2 = encoder.dequant_mxfp4(w2_w, w2_s)

                    p0, p1 = int(starts[e]), int(starts[e + 1])
                    n_raw = p1 - p0
                    if n_raw > 0:
                        tok_e = sorted_tok[p0:p1]
                        rw_e = sorted_rw[p0:p1]
                        if n_raw > max_toks_per_exp:
                            step = n_raw / max_toks_per_exp
                            sel = torch.arange(max_toks_per_exp, device=device, dtype=torch.float32) * step
                            sel_i = sel.long().clamp(max=n_raw - 1)
                            tok_e = tok_e[sel_i]
                            rw_e = rw_e[sel_i]
                        x_e = X_bf16[tok_e].float()
                        h_e = (
                            F.silu((x_e @ w1.T).clamp(max=SWIGLU_LIMIT))
                            * (x_e @ w3.T).clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
                            * rw_e.unsqueeze(-1)
                        )
                        y_e = h_e @ w2.T
                        # Defensive BOS/sink spike filter (> 5x median output norm)
                        if x_e.shape[0] >= 8:
                            yn = y_e.norm(dim=-1)
                            med_y = float(yn.median().item())
                            keep = yn <= 5.0 * max(med_y, 1e-6)
                            if int(keep.sum().item()) >= 4:
                                x_e, rw_e, h_e, y_e = x_e[keep], rw_e[keep], h_e[keep], y_e[keep]
                        n_e = int(x_e.shape[0])
                    else:
                        n_e = 0
                        x_e = rw_e = h_e = y_e = None

                    if n_e > 0:
                        # On-the-fly Empirical-Bayes shrunk H_in^(e) directly in rotated basis!
                        beta_e = 1024.0 / (n_e + 1024.0)
                        x_e_rot = encoder.rotate_1sided(x_e, encoder.H1024, suh)
                        H_in_e_rot = ((1.0 - beta_e) / float(n_e)) * (x_e_rot.T @ x_e_rot) + beta_e * H_in_layer_rot
                        ldlq_in_e = encoder.prepare_ldlq_from_hrot(H_in_e_rot, lam_in)

                        # On-the-fly Ledoit-Wolf diagonal-shrunk H_dn^(e) with p99 norm winsorization!
                        hn = h_e.norm(dim=-1)
                        p99 = float(torch.quantile(hn, 0.99).item()) if n_e >= 20 else float(hn.max().item())
                        hw = h_e * torch.clamp(p99 / hn.clamp(min=1e-8), max=1.0).unsqueeze(-1)
                        hw_diag = (hw.pow(2).sum(dim=0)) / float(n_e)
                        hw_rot = encoder.rotate_1sided(hw, encoder.H256, svh)
                        alpha_lw = min(0.95, 1536.0 / (n_e + 1536.0))
                        H_dn_e_rot = ((1.0 - alpha_lw) / float(n_e)) * (hw_rot.T @ hw_rot) + alpha_lw * encoder.rotate_diag_hessian(hw_diag, encoder.H256)
                        ldlq_dn_e = encoder.prepare_ldlq_from_hrot(H_dn_e_rot, lam_dn)
                    else:
                        zero_hit_count += 1
                        ldlq_in_e = ldlq_in_layer_fallback
                        ldlq_dn_e = None  # isotropic L2 fallback (never broken shared H_dn!)

                    # Batch w1 + w3 together ([4608, 5120]) for maximum GB10 SM occupancy
                    w13_rot = encoder.rotate_1sided(torch.cat([w1, w3], dim=0), encoder.H1024, suh)
                    pk13, rsc13, qu13 = encoder.encode_rotated_ldlq_plane(w13_rot, bg, ldlq_in_e, is_down=False, return_q_unit=(n_e > 0 and not vp_only_fallback))
                    # Note: PlaneU64V2 layout is [N/32, K/128, B, 32] uint2, and INTER=2304 is divisible by 32 (72 tiles!),
                    # so splitting pk13 in half along tile dim cleanly yields exact independent w1 and w3 PlaneU64V2 payloads!
                    half_pk13 = pk13.numel() // 2
                    pk1 = pk13[:half_pk13]
                    pk3 = pk13[half_pk13:]
                    r1 = rsc13[:INTER]
                    r3 = rsc13[INTER:]

                    w2_rot = encoder.rotate_1sided(w2, encoder.H256, svh)
                    pk2, r2, qu2 = encoder.encode_rotated_ldlq_plane(w2_rot, bd, ldlq_dn_e, is_down=True, return_q_unit=(n_e > 0 and not vp_only_fallback))

                    # Agent 2 Breakthrough #1: BOS-excluded SwiGLU damped ridge scalar alpha_{l,e}^* folded into w2 rscale
                    if n_e > 0 and not vp_only_fallback:
                        assert qu13 is not None and qu2 is not None
                        q1_hat = encoder.unrotate_1sided(qu13[:INTER] * r1.unsqueeze(-1), encoder.H1024, suh)
                        q3_hat = encoder.unrotate_1sided(qu13[INTER:] * r3.unsqueeze(-1), encoder.H1024, suh)
                        q2_hat = encoder.unrotate_1sided(qu2 * r2.unsqueeze(-1), encoder.H256, svh)
                        h_hat = (
                            F.silu((x_e @ q1_hat.T).clamp(max=SWIGLU_LIMIT))
                            * (x_e @ q3_hat.T).clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
                            * rw_e.unsqueeze(-1)
                        )
                        y_hat = h_hat @ q2_hat.T
                        den_y = float(y_hat.pow(2).sum().item())
                        if den_y > 1e-12:
                            num_y = float((y_e * y_hat).sum().item())
                            tok_energy = den_y / float(n_e)
                            lam_r = vp_ridge_lam * tok_energy
                            alpha_star = (num_y + lam_r * alpha_prior) / (den_y + lam_r)
                            alpha_star = max(0.60, min(1.60, alpha_star))
                        else:
                            alpha_star = alpha_prior
                    else:
                        alpha_star = alpha_prior

                    r2 = (r2 * alpha_star).contiguous()
                    alpha_vals.append(alpha_star)

                    chunks = (
                        pk1.cpu().numpy().tobytes(),
                        r1.cpu().numpy().tobytes(),
                        pk3.cpu().numpy().tobytes(),
                        r3.cpu().numpy().tobytes(),
                        pk2.cpu().numpy().tobytes(),
                        r2.cpu().numpy().tobytes(),
                    )
                    exp_start = bytes_written
                    for ch in chunks:
                        fout.write(ch)
                        bytes_written += len(ch)
                    expected_exp_sz = offsets[e + 1] - offsets[e]
                    assert (bytes_written - exp_start) == expected_exp_sz, (
                        f"L{layer:02d} E{e}: wrote {bytes_written - exp_start} != {expected_exp_sz}"
                    )

                    fut_cur = fut_next

        fout.flush()
        os.fsync(fout.fileno())

    assert bytes_written == PAYLOAD_OFFSET + payload_bytes
    tmp_path.replace(out_qtipa_path)
    assert verify_qtipa2_file(out_qtipa_path, QTIPA_V3_FLAGS), f"Verification failed for {out_qtipa_path}"
    dt = time.perf_counter() - t0
    stats = {
        "n_tokens_cal": T,
        "zero_hit_experts": zero_hit_count,
        "alpha_mean": float(np.mean(alpha_vals)),
        "alpha_min": float(np.min(alpha_vals)),
        "alpha_max": float(np.max(alpha_vals)),
    }
    return bytes_written, dt, stats


def parse_layers_arg(spec: str | None) -> list[int]:
    if not spec:
        return list(range(NUM_LAYERS))
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    uniq = sorted(set(out))
    for l in uniq:
        if not (0 <= l < NUM_LAYERS):
            raise ValueError(f"Layer out of range 0..39: {l}")
    return uniq


def write_manifest_v3(
    out_model_dir: Path, alloc: dict | None, lam_in: float, lam_dn: float, layers_dir: Path
) -> None:
    present_layers = []
    total_bytes = 0
    for l in range(NUM_LAYERS):
        p = layers_dir / f"layer-{l:02d}.qtipa"
        if p.is_file():
            present_layers.append(l)
            total_bytes += p.stat().st_size

    manifest = {
        "format": "dsv41-qtip-apex-k384",
        "version": "QTIP-APEX-V3",
        "layout": "QTIPA002 (uint2-plane coalesced [N/32][K/128][bits][32])",
        "lut": "qtip_lut4096_f16.bin (16384 B bijective zero-collision fib_2048x2+mul_1297)",
        "source_model": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "pruning": "0% (384/384 experts, B=1..7, per-expert Ledoit-Wolf H_dn & shrunk H_in, VP baked)",
        "layers_present": len(present_layers),
        "layer_ids_present": present_layers,
        "experts_per_layer": NUM_EXPERTS,
        "hidden_size": HIDDEN,
        "moe_intermediate_size": INTER,
        "hadamard_in": 1024,
        "hadamard_down": 256,
        "row_only": True,
        "vp_baked": True,
        "ldlq_lam_in": lam_in,
        "ldlq_lam_dn": lam_dn,
        "total_pack_bytes": total_bytes,
        "total_pack_gib": total_bytes / (1024 ** 3),
    }
    if alloc is not None:
        manifest["mean_payload_bpw"] = alloc.get("mean_payload_bpw")
        manifest["mean_effective_bpw"] = alloc.get("mean_effective_bpw")
        manifest["global_hist"] = alloc.get("global_hist")
    mp = out_model_dir / "fq15-k384" / "manifest.json"
    tmp = mp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.replace(mp)


def main() -> None:
    ap = argparse.ArgumentParser(description="Resumable streaming GPU packer for QTIP-APEX-V3 (QTIPA002, B=1..7)")
    ap.add_argument("--allocation", type=Path, default=DEFAULT_ALLOC)
    ap.add_argument("--xcal-dir", type=Path, default=DEFAULT_XCAL_DIR, help="Dir with X_cal_layer_XX.fp8 + .scale.f32 + router_topk_layer_XX.bin")
    ap.add_argument("--lut4096", type=Path, default=DEFAULT_LUT4096)
    ap.add_argument("--src-model-dir", type=Path, default=DEFAULT_SRC_MODEL)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_MODEL)
    ap.add_argument("--dl-dir", type=Path, default=DEFAULT_DL_DIR)
    ap.add_argument("--layers", type=str, default=None, help="Layer list/range, e.g. '16' or '0-39'")
    ap.add_argument("--lam-in", type=float, default=0.12)
    ap.add_argument("--lam-dn", type=float, default=0.12)
    ap.add_argument("--vp-ridge-lam", type=float, default=32.0)
    ap.add_argument("--vp-only-fallback", action="store_true", help="Skip per-expert ridge fit and apply empirical bit-pair prior alpha_bar directly")
    ap.add_argument("--gate-json", type=Path, default=APEX_DIR / "v3_l16_gate_results.json", help="Optional gate JSON to load empirical alpha_bar priors")
    ap.add_argument("--max-toks-per-exp", type=int, default=8192)
    ap.add_argument("--resume", action="store_true", default=True, help="Skip layers that already have verified QTIPA002 files (default: on)")
    ap.add_argument("--force", action="store_true", help="Re-pack layers even if valid .qtipa already exists")
    ap.add_argument("--no-symlink", action="store_true", help="Skip symlinking untouched files from --src-model-dir")
    ap.add_argument("--keep-existing-shards", action="store_true", help="Do not unlink pre-existing shards in --dl-dir")
    ap.add_argument("--smoke-mixed-rates", action="store_true", help="Cycle all V3 rates (1,2)..(6,7) if --allocation is absent")
    args = ap.parse_args()

    layers = parse_layers_arg(args.layers)

    vp_priors = dict(DEFAULT_VP_PRIORS)
    if args.gate_json is not None and args.gate_json.is_file():
        gd = json.loads(args.gate_json.read_text(encoding="utf-8"))
        for k, v in (gd.get("vp_priors_alpha_bar") or {}).items():
            bg, bd = map(int, k.split(","))
            vp_priors[(bg, bd)] = float(v)

    alloc = None
    if args.allocation.is_file():
        alloc = json.loads(args.allocation.read_text(encoding="utf-8"))
        layer_alloc = {int(row["layer"]): (row["b_gu"], row["b_dn"]) for row in alloc["layers"]}
    elif args.smoke_mixed_rates:
        smoke_pairs = [(1, 2), (1, 3), (2, 2), (2, 3), (2, 4), (3, 4), (3, 5), (4, 5), (4, 6), (5, 6), (6, 7)]
        bg_s = [smoke_pairs[e % len(smoke_pairs)][0] for e in range(NUM_EXPERTS)]
        bd_s = [smoke_pairs[e % len(smoke_pairs)][1] for e in range(NUM_EXPERTS)]
        layer_alloc = {l: (bg_s, bd_s) for l in layers}
        print("[info] Using --smoke-mixed-rates covering ALL V3 rates B=1..7", flush=True)
    else:
        raise FileNotFoundError(
            f"Missing allocation file {args.allocation}. Run solve_apex_v3_allocation.py first "
            f"(or pass --smoke-mixed-rates for a single-layer test)."
        )

    layers_dir = setup_output_model_dir(
        args.src_model_dir, args.out_dir, args.lut4096, symlink_src=not args.no_symlink
    )
    device = torch.device("cuda")
    encoder = ApexV3GpuEncoder(args.lut4096, device)

    todo = []
    for l in layers:
        out_p = layers_dir / f"layer-{l:02d}.qtipa"
        if args.resume and (not args.force) and verify_qtipa2_file(out_p, QTIPA_V3_FLAGS):
            print(f"[resume] L{l:02d} already packed & verified ({out_p.stat().st_size / 1024**3:.3f} GiB), skipping.", flush=True)
            continue
        todo.append(l)

    if not todo:
        print("All requested layers are already packed and verified!", flush=True)
        write_manifest_v3(args.out_dir, alloc, args.lam_in, args.lam_dn, layers_dir)
        return

    print(
        f"=== QTIP-APEX-V3 Packing {len(todo)} layers -> {args.out_dir} ===\n"
        f"    LUT={args.lut4096.name} (CB_RMS={encoder.cb_rms:.5f}) | "
        f"lam_in={args.lam_in} lam_dn={args.lam_dn} vp_ridge_lam={args.vp_ridge_lam} | "
        f"xcal_dir={args.xcal_dir}",
        flush=True,
    )
    t_all = time.perf_counter()

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_cur = pool.submit(download_raw_shard, todo[0], args.dl_dir, args.keep_existing_shards)
        for idx, l in enumerate(todo):
            fut_next = (
                pool.submit(download_raw_shard, todo[idx + 1], args.dl_dir, args.keep_existing_shards)
                if idx + 1 < len(todo)
                else None
            )
            shard_path, should_unlink = fut_cur.result()
            out_p = layers_dir / f"layer-{l:02d}.qtipa"
            b_gu_list, b_dn_list = layer_alloc[l]
            try:
                sz, dt, st = pack_single_layer_v3(
                    encoder=encoder,
                    layer=l,
                    shard_path=shard_path,
                    b_gu_list=b_gu_list,
                    b_dn_list=b_dn_list,
                    out_qtipa_path=out_p,
                    xcal_dir=args.xcal_dir,
                    src_model_dir=args.src_model_dir,
                    lam_in=args.lam_in,
                    lam_dn=args.lam_dn,
                    vp_ridge_lam=args.vp_ridge_lam,
                    vp_priors=vp_priors,
                    vp_only_fallback=args.vp_only_fallback,
                    max_toks_per_exp=args.max_toks_per_exp,
                )
                print(
                    f"[pack] L{l:02d} ({idx + 1}/{len(todo)}) -> {out_p.name} ({sz / 1024**3:.3f} GiB) in {dt:.1f}s | "
                    f"T={st['n_tokens_cal']} zero_hit={st['zero_hit_experts']} "
                    f"alpha_vp={st['alpha_mean']:.4f} [{st['alpha_min']:.3f},{st['alpha_max']:.3f}]",
                    flush=True,
                )
            finally:
                if should_unlink and shard_path.is_file():
                    shard_path.unlink()
                    print(f"  [rm] Unlinked raw shard {shard_path.name}", flush=True)

            write_manifest_v3(args.out_dir, alloc, args.lam_in, args.lam_dn, layers_dir)
            fut_cur = fut_next

    dt_all = time.perf_counter() - t_all
    print(f"=== Done packing {len(todo)} layers in {dt_all / 60.0:.2f} min ===", flush=True)


if __name__ == "__main__":
    main()
