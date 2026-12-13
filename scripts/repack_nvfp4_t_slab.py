#!/usr/bin/env python3
"""Offline one-time repack of a ModelOpt NVFP4 MoE checkpoint (e.g. QAD5500-Hybrid)
into pre-transposed contiguous T-slabs (`*.mlp.experts.t_slab.*`) for ~3x faster boot.

Eliminates:
  - 221,184 individual per-expert NVFP4 tensors -> 432 contiguous T-slab tensors
  - 7.7s boot-time GPU MoE transpose pass (already pre-transposed [K/2, N] & [K/16, N] on disk)
  - 153,389 small CUDA allocations + ~10.8 GB allocator rounding overhead

Non-routed weights (attention, GDN, mHC, router, shared_expert, LM-head, MTP) are copied
unchanged (preserving exact BF16/FP8/F32 dtypes); untouched shards (e.g. PLE) and config/
tokenizer files are symlinked to save disk space.
"""
import argparse
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

EXPERT_RE = re.compile(
    r"^(model\.language_model\.layers\.(\d+))\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale|weight_scale_2|input_scale)$"
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Repack NVFP4 MoE checkpoint into pre-transposed T-slabs")
    ap.add_argument("--src", required=True, help="Source HF safetensors checkpoint directory")
    ap.add_argument("--dst", required=True, help="Destination directory for T-slab checkpoint")
    ap.add_argument("--max-shard-gb", type=float, default=4.5, help="Max shard size in GB")
    args = ap.parse_args()

    t0 = time.monotonic()
    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve()
    dst.mkdir(parents=True, exist_ok=True)

    with open(src / "config.json") as f:
        cfg = json.load(f)
    text_cfg = cfg.get("text_config", cfg)
    num_layers = int(text_cfg["num_hidden_layers"])
    num_experts = int(text_cfg["num_experts"])
    h = int(text_cfg["hidden_size"])
    inter = int(text_cfg["moe_intermediate_size"])
    assert h % 64 == 0 and inter % 64 == 0, f"Expected 64-aligned h={h}, inter={inter}"

    index_path = src / "model.safetensors.index.json"
    with open(index_path) as f:
        index = json.load(f)
    weight_map: dict[str, str] = index["weight_map"]

    layer_expert_shards: dict[int, set[str]] = defaultdict(set)
    shard_has_routed: dict[str, bool] = defaultdict(bool)
    shard_passthrough_keys: dict[str, list[str]] = defaultdict(list)

    for key, shard in weight_map.items():
        m = EXPERT_RE.match(key)
        if m:
            layer_idx = int(m.group(2))
            layer_expert_shards[layer_idx].add(shard)
            shard_has_routed[shard] = True
        else:
            shard_passthrough_keys[shard].append(key)

    # Symlink all non-safetensors files + untouched safetensors shards (e.g. PLE shards)
    for entry in src.iterdir():
        if entry.name == "model.safetensors.index.json":
            continue
        if entry.suffix == ".safetensors":
            if not shard_has_routed.get(entry.name, False):
                target = dst / entry.name
                if not target.exists():
                    os.symlink(entry, target)
            continue
        target = dst / entry.name
        if not target.exists():
            os.symlink(entry, target)

    new_weight_map: dict[str, str] = {}
    symlinked_shards = 0
    for shard, keys in shard_passthrough_keys.items():
        if not shard_has_routed.get(shard, False):
            symlinked_shards += 1
            for k in keys:
                new_weight_map[k] = shard

    max_shard_bytes = int(args.max_shard_gb * (1024**3))
    out_tensors: dict[str, torch.Tensor] = {}
    out_bytes = 0
    shard_idx = 0
    written_shards: list[str] = []

    def flush_shard() -> None:
        nonlocal out_tensors, out_bytes, shard_idx
        if not out_tensors:
            return
        shard_idx += 1
        name = f"tslab-{shard_idx:05d}.safetensors"
        save_file(out_tensors, str(dst / name))
        for k in out_tensors:
            new_weight_map[k] = name
        written_shards.append(name)
        print(f"  wrote {name}: {len(out_tensors)} tensors, {out_bytes / 1e9:.2f} GB", flush=True)
        out_tensors = {}
        out_bytes = 0

    def add_tensor(name: str, tensor: torch.Tensor) -> None:
        nonlocal out_bytes
        nbytes = tensor.numel() * tensor.element_size()
        if out_tensors and out_bytes + nbytes > max_shard_bytes:
            flush_shard()
        out_tensors[name] = tensor.contiguous()
        out_bytes += nbytes

    # 1. Copy non-routed passthrough tensors from mixed shards (preserving exact dtypes)
    print("Phase 1: copying non-routed passthrough tensors from mixed shards...", flush=True)
    for shard in sorted(shard_has_routed.keys()):
        if not shard_has_routed[shard]:
            continue
        pkeys = shard_passthrough_keys.get(shard, [])
        if not pkeys:
            continue
        with safe_open(str(src / shard), framework="pt", device="cpu") as sf:
            for k in pkeys:
                add_tensor(k, sf.get_tensor(k))
    flush_shard()

    # 2. Layer-by-layer fused + pre-transposed NVFP4 T-slab packing
    print(f"Phase 2: packing {num_layers} layers x {num_experts} experts into pre-transposed T-slabs...", flush=True)
    proj_specs = [
        ("gate_proj", "gate", inter, h),
        ("up_proj", "up", inter, h),
        ("down_proj", "down", h, inter),
    ]
    proj_map = {full: short for full, short, _, _ in proj_specs}

    for layer_idx in range(num_layers):
        shards = sorted(layer_expert_shards.get(layer_idx, set()))
        if not shards:
            continue
        lp = f"model.language_model.layers.{layer_idx}"
        slabs_w = {
            short: torch.empty((num_experts, k_dim // 2, n_dim), dtype=torch.uint8)
            for _, short, n_dim, k_dim in proj_specs
        }
        slabs_s = {
            short: torch.empty((num_experts, k_dim // 16, n_dim), dtype=torch.uint8)
            for _, short, n_dim, k_dim in proj_specs
        }
        slabs_s2 = {
            short: torch.empty((num_experts,), dtype=torch.float32)
            for _, short, _, _ in proj_specs
        }

        filled = 0
        for shard in shards:
            with safe_open(str(src / shard), framework="pt", device="cpu") as sf:
                for key in sf.keys():
                    m = EXPERT_RE.match(key)
                    if not m or int(m.group(2)) != layer_idx:
                        continue
                    eid = int(m.group(3))
                    short = proj_map[m.group(4)]
                    kind = m.group(5)
                    t = sf.get_tensor(key)
                    if kind == "weight":
                        # Row-major [N, K/2] uint8 -> transposed [K/2, N] uint8
                        slabs_w[short][eid].copy_(t.view(torch.uint8).t())
                        filled += 1
                    elif kind == "weight_scale":
                        # Row-major [N, K/16] fp8-e4m3 (viewed as uint8) -> transposed [K/16, N] uint8
                        slabs_s[short][eid].copy_(t.view(torch.uint8).t())
                    elif kind == "weight_scale_2":
                        slabs_s2[short][eid] = float(t.reshape(-1)[0].item())

        expected = num_experts * 3
        assert filled == expected, f"Layer {layer_idx}: expected {expected} weights, got {filled}"
        for _, short, _, _ in proj_specs:
            add_tensor(f"{lp}.mlp.experts.t_slab.{short}_weight", slabs_w[short])
            add_tensor(f"{lp}.mlp.experts.t_slab.{short}_scale", slabs_s[short])
            add_tensor(f"{lp}.mlp.experts.t_slab.{short}_scale_2", slabs_s2[short])
        if (layer_idx + 1) % 8 == 0 or layer_idx == num_layers - 1:
            print(f"  packed layer {layer_idx + 1}/{num_layers} ({time.monotonic() - t0:.1f}s)", flush=True)
    flush_shard()

    new_index = {
        "metadata": index.get("metadata", {}),
        "weight_map": new_weight_map,
    }
    with open(dst / "model.safetensors.index.json", "w") as f:
        json.dump(new_index, f, indent=2, sort_keys=True)

    dt = time.monotonic() - t0
    print(
        f"DONE in {dt:.1f}s: {len(new_weight_map)} tensors across {len(written_shards)} new shards "
        f"+ {symlinked_shards} symlinked shards -> {dst}",
        flush=True,
    )


if __name__ == "__main__":
    main()
