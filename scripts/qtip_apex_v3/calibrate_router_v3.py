#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""
QTIP-APEX-V3 Teacher-Forced Router Alignment (`calibrate_router_v3.py`)
— 0 extra bytes VRAM, 0.000 ms decode latency overhead.

Given:
  - Teacher router pre-activations `router_u_layer_XX.f16` (from K384-V2 or teacher,
    or computed on-the-fly from `--teacher-xcal-dir` + original `gate.weight`)
  - Quantized router inputs `X_cal_layer_XX.fp8` (+ `.scale.f32`, or `.bf16`)
    dumped from the NEW quantized V3 checkpoint (e.g. `82G-V3`)

Fits each layer's `layers.{l}.ffn.gate.weight` (BF16 `[384, 5120]`) and
`layers.{l}.ffn.gate.bias` (FP32 `[384]`) via:
  1. Exact Closed-Form Ridge Initialization (auto-tuned lambda on 10% held-out val split):
       W_g^(0) = (U*^T H_q + lam * W_g*) (H_q^T H_q + lam * I)^{-1}
  2. 80-Step AdamW Top-6 Rank-Margin (m = 0.02 against teacher ranks 7..16 hard negatives)
     + Softmax-KL polish, evaluated AFTER exact BF16 rounding of `gate.weight` and FP32 `gate.bias`.
  3. Non-regression guard: picks the best of {original, ridge-BF16, AdamW-BF16} on held-out val.

SAFETY GUARANTEE:
  - Writes updated copies of ONLY the modified dense layer safetensors
    (`model-00003..00042-of-00048.safetensors`), atomically replacing symlinks inside the
    NEW `--model-dir` ONLY via `.v3tmp` + `os.replace()`.
  - NEVER writes through symlinks and explicitly refuses to touch any protected baseline
    checkpoint (`72G-V2`, `72G-K384`, `K384`, `K384-V2`, `75G-V2`, `78G-V2`).
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

NUM_LAYERS = 40
NUM_EXPERTS = 384
HIDDEN = 5120
TOP_K = 6
NEG_K = 10  # Teacher ranks 7..16 hard negatives (top 16 = 6 pos + 10 neg)

PROTECTED_CHECKPOINT_NAMES = {
    "DeepSeek-V4.1-Flash-1214-QTIP-APEX-K384",
    "DeepSeek-V4.1-Flash-1214-QTIP-APEX-72G-K384",
    "DeepSeek-V4.1-Flash-1214-QTIP-APEX-K384-V2",
    "DeepSeek-V4.1-Flash-1214-QTIP-APEX-72G-V2",
    "DeepSeek-V4.1-Flash-1214-QTIP-APEX-75G-V2",
    "DeepSeek-V4.1-Flash-1214-QTIP-APEX-78G-V2",
    "DeepSeek-V4.1-Flash-1214-QTIPWF-K384",
}


def assert_safe_target_dir(model_dir: Path) -> None:
    resolved = model_dir.resolve()
    for part in resolved.parts:
        if part in PROTECTED_CHECKPOINT_NAMES:
            raise PermissionError(
                f"SAFETY ABORT: Refusing to modify protected checkpoint directory {resolved}!"
            )
    if resolved.name in PROTECTED_CHECKPOINT_NAMES:
        raise PermissionError(f"SAFETY ABORT: Refusing to modify {resolved}!")


def load_xcal_bf16(xcal_dir: Path, layer: int, device: torch.device) -> torch.Tensor:
    """Load `X_cal_layer_XX.fp8` (+ `.scale.f32`) or `.bf16` onto GPU as BF16 `[T, 5120]`."""
    fp8_p = xcal_dir / f"X_cal_layer_{layer:02d}.fp8"
    bf16_p = xcal_dir / f"X_cal_layer_{layer:02d}.bf16"
    if fp8_p.is_file():
        scale_p = xcal_dir / f"X_cal_layer_{layer:02d}.scale.f32"
        if not scale_p.is_file():
            scale_p = xcal_dir / f"X_cal_layer_{layer:02d}.fp8.scale.f32"
        if not scale_p.is_file():
            raise FileNotFoundError(f"Missing scale file for {fp8_p}")
        raw_u8 = np.fromfile(fp8_p, dtype=np.uint8)
        assert raw_u8.size % HIDDEN == 0
        T = raw_u8.size // HIDDEN
        scales = np.fromfile(scale_p, dtype="<f4")
        assert scales.size == T
        X_bf16 = torch.empty((T, HIDDEN), device=device, dtype=torch.bfloat16)
        raw_mat = raw_u8.reshape(T, HIDDEN)
        for s0 in range(0, T, 4096):
            s1 = min(s0 + 4096, T)
            u_t = torch.from_numpy(raw_mat[s0:s1]).to(device)
            sc_t = torch.from_numpy(scales[s0:s1]).to(device)
            X_bf16[s0:s1] = (u_t.view(torch.float8_e4m3fn).float() * sc_t.unsqueeze(-1)).to(torch.bfloat16)
        return X_bf16
    elif bf16_p.is_file():
        raw_u16 = np.fromfile(bf16_p, dtype=np.uint16)
        assert raw_u16.size % HIDDEN == 0
        T = raw_u16.size // HIDDEN
        return torch.from_numpy(raw_u16.reshape(T, HIDDEN).view(np.int16).copy()).view(torch.bfloat16).to(device)
    raise FileNotFoundError(f"Missing X_cal_layer_{layer:02d}.fp8 (or .bf16) in {xcal_dir}")


def load_teacher_router_u(
    teacher_dir: Path,
    layer: int,
    W_orig_f32: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """
    Load teacher router pre-activations `u_l^* = h_l^* @ W_g*^T` `[T, 384]` as float32 on GPU.
    Supports `router_u_layer_XX.f16` (primary), `.bf16`, `.f32`, or computes from teacher
    `X_cal_layer_XX.{fp8,bf16}` + `W_orig_f32` if `router_u` file is absent.
    """
    f16_p = teacher_dir / f"router_u_layer_{layer:02d}.f16"
    bf16_p = teacher_dir / f"router_u_layer_{layer:02d}.bf16"
    f32_p = teacher_dir / f"router_u_layer_{layer:02d}.f32"

    if f16_p.is_file():
        arr = np.fromfile(f16_p, dtype="<f2")
        assert arr.size % NUM_EXPERTS == 0
        return torch.from_numpy(arr.reshape(-1, NUM_EXPERTS).copy()).to(device, dtype=torch.float32)
    if bf16_p.is_file():
        arr = np.fromfile(bf16_p, dtype=np.uint16)
        assert arr.size % NUM_EXPERTS == 0
        return torch.from_numpy(arr.reshape(-1, NUM_EXPERTS).view(np.int16).copy()).view(torch.bfloat16).to(device, dtype=torch.float32)
    if f32_p.is_file():
        arr = np.fromfile(f32_p, dtype="<f4")
        assert arr.size % NUM_EXPERTS == 0
        return torch.from_numpy(arr.reshape(-1, NUM_EXPERTS).copy()).to(device, dtype=torch.float32)

    # Fallback: compute u* from teacher X_cal_layer_XX + original W_g*
    X_t = load_xcal_bf16(teacher_dir, layer, device)
    T = int(X_t.shape[0])
    U = torch.empty((T, NUM_EXPERTS), device=device, dtype=torch.float32)
    WT = W_orig_f32.T.contiguous()
    for s0 in range(0, T, 4096):
        s1 = min(s0 + 4096, T)
        U[s0:s1] = X_t[s0:s1].float() @ WT
    return U


def dsv41_route_scores(u: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact DeepSeek-V4.1 selection score: sqrt(softplus(u)) + b."""
    return torch.sqrt(F.softplus(u).clamp(min=1e-12)) + b.unsqueeze(0)


@torch.no_grad()
def eval_router_metrics(
    X_bf16: torch.Tensor,
    W_f32: torch.Tensor,
    b_f32: torch.Tensor,
    ref_top6: torch.Tensor,
    ref_scores: torch.Tensor,
) -> dict[str, float]:
    """Evaluate exact Top-6 token flip rate, pick flip rate, Top-1 flip rate, and score RMSE."""
    T = int(X_bf16.shape[0])
    WT = W_f32.T.contiguous()
    tok_flips = 0
    pick_flips = 0
    top1_flips = 0
    sq_err = 0.0
    for s0 in range(0, T, 4096):
        s1 = min(s0 + 4096, T)
        u = X_bf16[s0:s1].float() @ WT
        sc = dsv41_route_scores(u, b_f32)
        sq_err += float((sc - ref_scores[s0:s1]).pow(2).sum().item())
        _, pred_top6 = torch.topk(sc, TOP_K, dim=-1)
        rt6 = ref_top6[s0:s1]
        # Top-1 flip
        top1_flips += int((pred_top6[:, 0] != rt6[:, 0]).sum().item())
        # Set membership match for Top-6: compare [B, 6, 1] == [B, 1, 6]
        matches = (pred_top6.unsqueeze(2) == rt6.unsqueeze(1)).any(dim=2).sum(dim=1)  # [B] in 0..6
        tok_flips += int((matches < TOP_K).sum().item())
        pick_flips += int((TOP_K - matches).sum().item())
    return {
        "tok_top6_flip_pct": 100.0 * tok_flips / max(T, 1),
        "pick_top6_flip_pct": 100.0 * pick_flips / max(T * TOP_K, 1),
        "top1_flip_pct": 100.0 * top1_flips / max(T, 1),
        "score_rmse": math.sqrt(sq_err / max(T * NUM_EXPERTS, 1)),
    }


def solve_closed_form_ridge(
    X_tr_bf16: torch.Tensor,
    U_tr_f32: torch.Tensor,
    W_orig_f32: torch.Tensor,
    lam_grid: tuple[float, ...],
    X_val_bf16: torch.Tensor,
    b_orig_f32: torch.Tensor,
    val_top6: torch.Tensor,
    val_scores: torch.Tensor,
) -> tuple[torch.Tensor, float, dict[str, float]]:
    """
    Closed-form Ridge initialization:
      W_g^(0) = (U*^T H_q + lam * W_g*) (H_q^T H_q + lam * I)^{-1}
    Accumulates G = H_q^T H_q and C = U*^T H_q ONCE in FP64, then sweeps `lam_grid`
    in < 0.3s total to pick the best BF16-rounded initialization on the held-out val split!
    """
    device = X_tr_bf16.device
    T_tr = int(X_tr_bf16.shape[0])
    G = torch.zeros((HIDDEN, HIDDEN), device=device, dtype=torch.float64)
    C = torch.zeros((NUM_EXPERTS, HIDDEN), device=device, dtype=torch.float64)
    for s0 in range(0, T_tr, 4096):
        s1 = min(s0 + 4096, T_tr)
        xf = X_tr_bf16[s0:s1].to(torch.float64)
        uf = U_tr_f32[s0:s1].to(torch.float64)
        G.addmm_(xf.T, xf)
        C.addmm_(uf.T, xf)

    mean_diag = max(float(G.diag().mean().item()), 1e-12)
    W0_64 = W_orig_f32.to(torch.float64)
    eye = torch.eye(HIDDEN, device=device, dtype=torch.float64)

    best_W = W_orig_f32.clone()
    best_lam = 0.0
    best_metrics = eval_router_metrics(X_val_bf16, W_orig_f32, b_orig_f32, val_top6, val_scores)

    for lam_rel in lam_grid:
        lam = lam_rel * mean_diag
        A = G + lam * eye
        rhs = (C + lam * W0_64).T  # [5120, 384]
        try:
            L = torch.linalg.cholesky(A)
            W_cand = torch.cholesky_solve(rhs, L).T.to(torch.float32)
        except RuntimeError:
            W_cand = torch.linalg.solve(A, rhs).T.to(torch.float32)
        W_cand_bf16_f32 = W_cand.to(torch.bfloat16).float()
        m = eval_router_metrics(X_val_bf16, W_cand_bf16_f32, b_orig_f32, val_top6, val_scores)
        if (m["pick_top6_flip_pct"], m["tok_top6_flip_pct"], m["score_rmse"]) < (
            best_metrics["pick_top6_flip_pct"],
            best_metrics["tok_top6_flip_pct"],
            best_metrics["score_rmse"],
        ):
            best_W = W_cand
            best_lam = lam_rel
            best_metrics = m

    return best_W, best_lam, best_metrics


def adamw_margin_kl_polish(
    X_tr_bf16: torch.Tensor,
    U_tr_f32: torch.Tensor,
    tr_top16: torch.Tensor,
    tr_scores: torch.Tensor,
    W_init: torch.Tensor,
    b_init: torch.Tensor,
    steps: int = 80,
    margin: float = 0.02,
    tau: float = 0.05,
    gamma_margin: float = 20.0,
    lr_w: float = 5e-4,
    lr_b: float = 1e-3,
    batch_size: int = 4096,
    anchor_w: float = 1e-4,
    anchor_b: float = 1e-2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    80-step AdamW polish minimizing:
      L = KL(softmax(s*/tau) || softmax(s~/tau))
        + gamma * mean_{i in Top6, j in Rank7..16} max(0, m - (s~_i - s~_j))
        + light L2 anchor to preserve generalization and bias scale.
    """
    device = X_tr_bf16.device
    T_tr = int(X_tr_bf16.shape[0])
    W = W_init.clone().detach().requires_grad_(True)
    b = b_init.clone().detach().requires_grad_(True)
    W_anchor = W_init.detach()
    b_anchor = b_init.detach()

    opt = torch.optim.AdamW(
        [
            {"params": [W], "lr": lr_w, "weight_decay": 0.0},
            {"params": [b], "lr": lr_b, "weight_decay": 0.0},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr_w * 0.05)

    # Precompute teacher softmax probs on top-16 support (exact & super fast!) or full 384
    inv_tau = 1.0 / tau
    gen = torch.Generator(device=device).manual_seed(2026)

    for _step in range(steps):
        if T_tr > batch_size:
            idx = torch.randint(0, T_tr, (batch_size,), generator=gen, device=device)
            xb = X_tr_bf16[idx].float()
            t16 = tr_top16[idx]
            sc_ref = tr_scores[idx]
        else:
            xb = X_tr_bf16.float()
            t16 = tr_top16
            sc_ref = tr_scores

        opt.zero_grad(set_to_none=True)
        u_pred = xb @ W.T
        sc_pred = dsv41_route_scores(u_pred, b)

        # 1. Softmax-KL across all 384 experts (sharp temperature tau around Top-6 boundary)
        p_ref = F.softmax(sc_ref * inv_tau, dim=-1)
        log_q = F.log_softmax(sc_pred * inv_tau, dim=-1)
        loss_kl = F.kl_div(log_q, p_ref, reduction="batchmean")

        # 2. Pairwise Top-6 vs Rank 7..16 hard-negative margin hinge (m = 0.02)
        sc_top16 = sc_pred.gather(1, t16)  # [B, 16]
        s_pos = sc_top16[:, :TOP_K]        # [B, 6]
        s_neg = sc_top16[:, TOP_K:]        # [B, 10]
        # Pairwise difference [B, 6, 10]
        diff = s_pos.unsqueeze(2) - s_neg.unsqueeze(1)
        loss_margin = F.relu(margin - diff).mean()

        # 3. Light L2 regularization toward ridge init / teacher bias
        loss_reg = anchor_w * (W - W_anchor).pow(2).mean() + anchor_b * (b - b_anchor).pow(2).mean()

        loss = loss_kl + gamma_margin * loss_margin + loss_reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_([W, b], max_norm=2.0)
        opt.step()
        sched.step()

    return W.detach(), b.detach()


def rewrite_layer_safetensors_safely(
    model_dir: Path,
    layer: int,
    new_gate_w_bf16: torch.Tensor,
    new_gate_b_f32: torch.Tensor,
) -> Path:
    """
    Atomically replaces `model-{layer+3:05d}-of-00048.safetensors` inside `model_dir`
    with a NEW standalone file containing updated `layers.{l}.ffn.gate.{weight,bias}`
    and exact copies of all other tensors in that shard.
    NEVER modifies any symlink target (e.g. `72G-V2`).
    """
    assert_safe_target_dir(model_dir)
    shard_name = f"model-{layer + 3:05d}-of-00048.safetensors"
    dst_path = model_dir / shard_name
    if not dst_path.exists():
        raise FileNotFoundError(f"Missing dense layer shard {dst_path}")

    # Record original target inode/mtime if symlink so we can assert it was untouched!
    src_target = dst_path.resolve() if dst_path.is_symlink() else None
    src_stat_before = os.stat(src_target) if src_target is not None else None

    w_key = f"layers.{layer}.ffn.gate.weight"
    b_key_candidates = [f"layers.{layer}.ffn.gate.bias", f"layers.{layer}.ffn.gate.e_score_correction_bias"]

    tensors: dict[str, torch.Tensor] = {}
    metadata: dict[str, str] | None = None
    found_b_key = None
    with safe_open(str(dst_path), framework="pt", device="cpu") as sf:
        metadata = sf.metadata()
        for k in sf.keys():
            tensors[k] = sf.get_tensor(k)
            if k in b_key_candidates:
                found_b_key = k

    if w_key not in tensors:
        raise KeyError(f"Missing {w_key} in {dst_path}")
    if found_b_key is None:
        raise KeyError(f"Missing router bias key in {dst_path}")

    orig_w = tensors[w_key]
    orig_b = tensors[found_b_key]
    assert orig_w.shape == (NUM_EXPERTS, HIDDEN) and orig_w.dtype == torch.bfloat16, (
        f"Unexpected {w_key}: {orig_w.shape} {orig_w.dtype}"
    )
    assert orig_b.shape == (NUM_EXPERTS,) and orig_b.dtype == torch.float32, (
        f"Unexpected {found_b_key}: {orig_b.shape} {orig_b.dtype}"
    )

    tensors[w_key] = new_gate_w_bf16.cpu().to(torch.bfloat16).contiguous()
    tensors[found_b_key] = new_gate_b_f32.cpu().to(torch.float32).contiguous()

    tmp_path = model_dir / f".{shard_name}.v3tmp"
    save_file(tensors, str(tmp_path), metadata=metadata or {})
    # Atomically replace symlink (or old file) inside model_dir ONLY!
    os.replace(tmp_path, dst_path)

    # Hard post-condition checks
    assert not dst_path.is_symlink(), f"{dst_path} is still a symlink!"
    if src_target is not None and src_stat_before is not None:
        src_stat_after = os.stat(src_target)
        assert (
            src_stat_after.st_ino == src_stat_before.st_ino
            and src_stat_after.st_mtime_ns == src_stat_before.st_mtime_ns
        ), "CRITICAL: source symlink target metadata changed!"
    return dst_path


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
    layers = sorted(set(out))
    for l in layers:
        if not (0 <= l < NUM_LAYERS):
            raise ValueError(f"Layer index {l} out of range 0..{NUM_LAYERS - 1}")
    return layers


def main() -> None:
    ap = argparse.ArgumentParser(
        description="QTIP-APEX-V3 Teacher-Forced Router Alignment (Ridge + 80-step AdamW margin/KL)"
    )
    ap.add_argument("--model-dir", type=Path, required=True, help="NEW V3 model directory (e.g. .../QTIP-APEX-82G-V3)")
    ap.add_argument("--teacher-dir", type=Path, required=True, help="Dir with teacher router_u_layer_XX.f16 (or teacher X_cal)")
    ap.add_argument("--quant-xcal-dir", type=Path, required=True, help="Dir with quantized X_cal_layer_XX.fp8 (+ .scale.f32)")
    ap.add_argument("--layers", type=str, default=None, help="Layer range/list, e.g. '0-39' or '16'")
    ap.add_argument("--steps", type=int, default=80, help="AdamW polish steps (default: 80)")
    ap.add_argument("--margin", type=float, default=0.02, help="Top-6 vs Rank 7..16 hinge margin (default: 0.02)")
    ap.add_argument("--tau", type=float, default=0.05, help="Softmax-KL temperature (default: 0.05)")
    ap.add_argument("--gamma-margin", type=float, default=20.0, help="Weight of Top-6 margin loss (default: 20.0)")
    ap.add_argument("--val-frac", type=float, default=0.10, help="Held-out validation fraction (default: 0.10)")
    ap.add_argument(
        "--corpus-json",
        type=Path,
        default=None,
        help="Optional corpus JSON (e.g. broad_cal_chunks_1024.json) to deterministically exclude BOS/pos-0 rows when dumps were collected with --no-skip-bos for guaranteed 1:1 row alignment",
    )
    ap.add_argument(
        "--allow-len-mismatch",
        action="store_true",
        help="Allow truncating to min(T_q, T_t) if row counts differ (NOT recommended unless alignment verified)",
    )
    ap.add_argument("--dry-run", action="store_true", help="Fit and report metrics without modifying any safetensors")
    ap.add_argument("--out-json", type=Path, default=None, help="Path to write calibration summary JSON")
    args = ap.parse_args()

    if not args.dry_run:
        assert_safe_target_dir(args.model_dir)

    layers = parse_layers_arg(args.layers)
    device = torch.device("cuda")
    t_all = time.perf_counter()

    # Optional deterministic non-BOS mask from corpus JSON (for 1:1 aligned --no-skip-bos dumps)
    non_bos_mask_np: np.ndarray | None = None
    if args.corpus_json is not None and args.corpus_json.is_file():
        cdata = json.loads(args.corpus_json.read_text(encoding="utf-8"))
        mask_list = []
        for ch in cdata.get("chunks", []):
            ids = ch["token_ids"] if isinstance(ch, dict) else ch
            for pos, tid in enumerate(ids):
                mask_list.append(pos != 0 and int(tid) != 0)
        non_bos_mask_np = np.asarray(mask_list, dtype=bool)
        print(f"[corpus] Built deterministic non-BOS mask: {int(non_bos_mask_np.sum())}/{len(non_bos_mask_np)} rows kept", flush=True)

    print(
        f"=== QTIP-APEX-V3 Router Alignment ({len(layers)} layers, steps={args.steps}, m={args.margin}, dry_run={args.dry_run}) ===\n"
        f"{'L':>3s} {'T':>6s} | {'Bef tok%':>8s} {'Rdg tok%':>8s} {'Aft tok%':>8s} | "
        f"{'Bef pk%':>7s} {'Aft pk%':>7s} | {'Bef T1%':>7s} {'Aft T1%':>7s} | {'pick':>6s} {'dt':>5s}",
        flush=True,
    )
    print("-" * 98, flush=True)

    layer_reports = []
    for l in layers:
        t0 = time.perf_counter()
        shard = args.model_dir / f"model-{l + 3:05d}-of-00048.safetensors"
        with safe_open(str(shard), framework="pt", device="cpu") as sf:
            keys = set(sf.keys())
            b_key = f"layers.{l}.ffn.gate.bias" if f"layers.{l}.ffn.gate.bias" in keys else f"layers.{l}.ffn.gate.e_score_correction_bias"
            W_orig = sf.get_tensor(f"layers.{l}.ffn.gate.weight").to(device, dtype=torch.float32)
            b_orig = sf.get_tensor(b_key).to(device, dtype=torch.float32)

        X_q = load_xcal_bf16(args.quant_xcal_dir, l, device)
        U_t = load_teacher_router_u(args.teacher_dir, l, W_orig, device)
        if int(X_q.shape[0]) != int(U_t.shape[0]):
            msg = (
                f"L{l:02d} row count mismatch: quant X_cal={int(X_q.shape[0])} vs teacher router_u={int(U_t.shape[0])}. "
                f"Collect both teacher & quant dumps with `--skip-bos --outlier-mult 1e30` (or `--no-skip-bos` + `--corpus-json`) "
                f"for guaranteed 1:1 token alignment!"
            )
            if not args.allow_len_mismatch:
                raise ValueError(msg)
            print(f"[WARN] {msg}", flush=True)
        T = min(int(X_q.shape[0]), int(U_t.shape[0]))
        X_q = X_q[:T]
        U_t = U_t[:T]

        if non_bos_mask_np is not None and len(non_bos_mask_np) >= T:
            keep = torch.from_numpy(non_bos_mask_np[:T]).to(device)
            X_q = X_q[keep]
            U_t = U_t[keep]
            T = int(X_q.shape[0])

        # Verify token-index alignment at start, middle, and end before fitting!
        with torch.no_grad():
            check_starts = [0, max(0, T // 2 - 64), max(0, T - 128)]
            corrs = []
            WT0 = W_orig.T.contiguous()
            for cs in check_starts:
                ce = min(cs + 128, T)
                u_q_sub = (X_q[cs:ce].float() @ WT0).reshape(-1)
                u_t_sub = U_t[cs:ce].reshape(-1)
                c = float(F.cosine_similarity(u_q_sub.unsqueeze(0), u_t_sub.unsqueeze(0)).item())
                corrs.append(c)
            if min(corrs) < 0.70:
                raise RuntimeError(
                    f"L{l:02d} token misalignment detected! cos(u_q, u_t) at start/mid/end = {[round(x, 3) for x in corrs]}"
                )

        # Compute teacher selection scores & top-16 (ranks 1..6 pos, 7..16 hard neg)
        S_t = dsv41_route_scores(U_t, b_orig)
        _, top16_t = torch.topk(S_t, TOP_K + NEG_K, dim=-1)
        top6_t = top16_t[:, :TOP_K]

        # Deterministic contiguous split (last val_frac held out)
        n_val = max(128, min(T // 5, int(round(T * args.val_frac))))
        n_tr = T - n_val
        assert n_tr >= 128, f"Not enough calibration tokens T={T}"

        X_tr, X_val = X_q[:n_tr], X_q[n_tr:]
        U_tr = U_t[:n_tr]
        S_tr, S_val = S_t[:n_tr], S_t[n_tr:]
        top16_tr = top16_t[:n_tr]
        top6_val = top6_t[n_tr:]

        m_before = eval_router_metrics(X_val, W_orig, b_orig, top6_val, S_val)

        # Stage 1: Closed-form Ridge initialization (sweeping relative lambda grid)
        W_ridge, best_lam, m_ridge = solve_closed_form_ridge(
            X_tr, U_tr, W_orig,
            lam_grid=(0.005, 0.02, 0.05, 0.15, 0.50),
            X_val_bf16=X_val, b_orig_f32=b_orig, val_top6=top6_val, val_scores=S_val,
        )

        # Stage 2: 80-step AdamW Top-6 margin + Softmax-KL polish
        W_adam, b_adam = adamw_margin_kl_polish(
            X_tr, U_tr, top16_tr, S_tr, W_ridge, b_orig,
            steps=args.steps, margin=args.margin, tau=args.tau, gamma_margin=args.gamma_margin,
        )
        W_adam_bf16 = W_adam.to(torch.bfloat16)
        m_adam = eval_router_metrics(X_val, W_adam_bf16.float(), b_adam, top6_val, S_val)

        # Non-regression selection on held-out val (after exact BF16 weight rounding!)
        cands = [
            ("orig", W_orig.to(torch.bfloat16), b_orig, m_before),
            ("ridge", W_ridge.to(torch.bfloat16), b_orig, m_ridge),
            ("adamw", W_adam_bf16, b_adam, m_adam),
        ]
        chosen_name, W_best_bf16, b_best_f32, m_after = min(
            cands, key=lambda c: (c[3]["pick_top6_flip_pct"], c[3]["tok_top6_flip_pct"], c[3]["score_rmse"])
        )

        if not args.dry_run and chosen_name != "orig":
            rewrite_layer_safetensors_safely(args.model_dir, l, W_best_bf16, b_best_f32)

        dt = time.perf_counter() - t0
        print(
            f"L{l:02d} {T:6d} | {m_before['tok_top6_flip_pct']:7.2f}% {m_ridge['tok_top6_flip_pct']:7.2f}% "
            f"{m_after['tok_top6_flip_pct']:7.2f}% | {m_before['pick_top6_flip_pct']:6.2f}% {m_after['pick_top6_flip_pct']:6.2f}% | "
            f"{m_before['top1_flip_pct']:6.2f}% {m_after['top1_flip_pct']:6.2f}% | {chosen_name:>6s} {dt:4.1f}s",
            flush=True,
        )
        layer_reports.append(
            {
                "layer": l,
                "T": T,
                "n_val": n_val,
                "best_ridge_lam": best_lam,
                "chosen": chosen_name,
                "before": m_before,
                "ridge": m_ridge,
                "adamw": m_adam,
                "after": m_after,
            }
        )

    bef_tok = float(np.mean([r["before"]["tok_top6_flip_pct"] for r in layer_reports]))
    aft_tok = float(np.mean([r["after"]["tok_top6_flip_pct"] for r in layer_reports]))
    bef_pk = float(np.mean([r["before"]["pick_top6_flip_pct"] for r in layer_reports]))
    aft_pk = float(np.mean([r["after"]["pick_top6_flip_pct"] for r in layer_reports]))
    bef_t1 = float(np.mean([r["before"]["top1_flip_pct"] for r in layer_reports]))
    aft_t1 = float(np.mean([r["after"]["top1_flip_pct"] for r in layer_reports]))

    print("-" * 98, flush=True)
    print(
        f"MEAN ({len(layer_reports)}L): Top-6 tok flip {bef_tok:.2f}% -> {aft_tok:.2f}% "
        f"(pick {bef_pk:.2f}% -> {aft_pk:.2f}%, Top-1 {bef_t1:.2f}% -> {aft_t1:.2f}%) "
        f"in {time.perf_counter() - t_all:.1f}s",
        flush=True,
    )

    out_json = args.out_json or (args.model_dir / "fq15-k384" / "router_calib_v3.json")
    summary = {
        "model_dir": str(args.model_dir),
        "dry_run": args.dry_run,
        "steps": args.steps,
        "margin": args.margin,
        "tau": args.tau,
        "gamma_margin": args.gamma_margin,
        "mean_before_tok_top6_flip_pct": round(bef_tok, 4),
        "mean_after_tok_top6_flip_pct": round(aft_tok, 4),
        "mean_before_pick_top6_flip_pct": round(bef_pk, 4),
        "mean_after_pick_top6_flip_pct": round(aft_pk, 4),
        "mean_before_top1_flip_pct": round(bef_t1, 4),
        "mean_after_top1_flip_pct": round(aft_t1, 4),
        "layers": layer_reports,
    }
    if not args.dry_run or args.out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_json.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        tmp.replace(out_json)
        print(f"Saved router calibration report to {out_json}", flush=True)


if __name__ == "__main__":
    main()
