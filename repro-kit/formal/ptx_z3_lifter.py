#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""General-purpose `sm_121a` PTX basic-block / guarded-CFG to Z3 symbolic lifter.

Parses real `nvcc -ptx -arch=sm_121a` PTX `.entry` / `.func` bodies (and sliced
regions), lifts integer `BitVec` and IEEE-754 `FP32` (with explicit PTX `.ftz`
subnormal flushing and sound bounded-ULP `div.approx`/`rcp.approx` models)
directly into Z3 SMT formulas via path-exact forward guarded-CFG symbolic
execution, and supports PTX-level AST mutation injection for Kraken Stage-3
mutation-sensitivity auditing.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import re
from typing import Callable, Iterable

import z3


# ---------------------------------------------------------------------------
# PTX AST & Parser
# ---------------------------------------------------------------------------

_ENTRY_OR_FUNC_RE = re.compile(
    r"(?:\.visible\s+)?\.(entry|func)\s+"
    r"(?:\([^)]*\)\s+)?"
    r"([A-Za-z0-9_$.]+)\s*\("
)
_PARAM_DECL_RE = re.compile(
    r"\.param\s+\.([a-z0-9]+)"
    r"(?:\s+\.ptr(?:\s+\.(?:global|shared|const|local))?(?:\s+\.align\s+\d+)?)?"
    r"\s+([A-Za-z0-9_$.]+)"
)
_REG_DECL_RE = re.compile(
    r"\.reg\s+\.([a-z0-9]+)\s+(%[A-Za-z0-9_]+)(?:<(\d+)>)?"
)
_LABEL_RE = re.compile(r"^(\$?[A-Za-z_][A-Za-z0-9_$.]*):$")
_GUARD_RE = re.compile(r"^@(!?)(%[A-Za-z0-9_]+)\s+(.*)$")
_HEX_F32_RE = re.compile(r"^0[fF]([0-9A-Fa-f]{8})$")
_HEX_F64_RE = re.compile(r"^0[dD]([0-9A-Fa-f]{16})$")
_INT_LIT_RE = re.compile(r"^[+-]?(?:0[xX][0-9A-Fa-f]+|[0-9]+)[uU]?$")
_MEM_OPERAND_RE = re.compile(r"^\[(.+)\]$")
_MEM_OFFSET_RE = re.compile(r"^([^\s+]+)\s*\+\s*([+-]?(?:0[xX][0-9A-Fa-f]+|\d+))$")


@dataclass(frozen=True)
class PtxParam:
    name: str
    ptype: str
    width: int


@dataclass(frozen=True)
class PtxInstr:
    index: int
    raw: str
    opcode: str
    operands: tuple[str, ...]
    guard_pred: str | None = None
    guard_negated: bool = False
    label: str | None = None

    @property
    def base_op(self) -> str:
        return self.opcode.split(".", 1)[0]

    @property
    def modifiers(self) -> tuple[str, ...]:
        parts = self.opcode.split(".")
        return tuple(parts[1:]) if len(parts) > 1 else ()


@dataclass(frozen=True)
class PtxBasicBlock:
    label: str
    instrs: tuple[PtxInstr, ...]


@dataclass(frozen=True)
class PtxFunction:
    name: str
    kind: str  # "entry", "func", or "snippet"
    params: tuple[PtxParam, ...]
    reg_widths: dict[str, int]
    instrs: tuple[PtxInstr, ...]
    blocks: tuple[PtxBasicBlock, ...]

    def instruction_count(self) -> int:
        return sum(1 for ins in self.instrs if ins.label is None)


def _ptx_type_width(ptype: str) -> int:
    if ptype == "pred":
        return 1
    m = re.search(r"(\d+)$", ptype)
    if m:
        return int(m.group(1))
    return 32


def _reg_prefix_default_width(reg: str) -> int:
    if reg.startswith("%p"):
        return 1
    if reg.startswith("%rs") or reg.startswith("%h"):
        return 16
    if reg.startswith("%rd") or reg.startswith("%fd"):
        return 64
    if reg.startswith("%r") or reg.startswith("%f"):
        return 32
    if reg.startswith(("%ctaid.", "%tid.", "%ntid.", "%nctaid.", "%laneid", "%warpid")):
        return 32
    return 32


def extract_ptx_function_text(ptx_text: str, name: str) -> str:
    """Extract a `.entry` or `.func` definition (header + `{ ... }` body) by exact name."""
    pattern = re.compile(
        rf"(?:\.visible\s+)?\.(?:entry|func)\s+(?:\([^)]*\)\s+)?{re.escape(name)}\s*\("
    )
    match = pattern.search(ptx_text)
    if match is None:
        raise ValueError(f"PTX function/entry '{name}' not found")
    start = match.start()
    brace_open = ptx_text.find("{", match.end())
    if brace_open < 0:
        raise ValueError(f"PTX function/entry '{name}' has no body '{{'")
    depth = 0
    in_line_comment = False
    in_block_comment = False
    i = brace_open
    n = len(ptx_text)
    while i < n:
        ch = ptx_text[i]
        nxt = ptx_text[i + 1] if i + 1 < n else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
        elif in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 1
        else:
            if ch == "/" and nxt == "/":
                in_line_comment = True
                i += 1
            elif ch == "/" and nxt == "*":
                in_block_comment = True
                i += 1
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return ptx_text[start : i + 1]
        i += 1
    raise ValueError(f"Unclosed brace while extracting PTX function '{name}'")


def _strip_comments(text: str) -> str:
    # Remove /* ... */ and // ... comments without disturbing hex floats or labels.
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    lines = []
    for line in text.splitlines():
        idx = line.find("//")
        if idx >= 0:
            line = line[:idx]
        lines.append(line)
    return "\n".join(lines)


def _split_operands(operand_str: str) -> tuple[str, ...]:
    if not operand_str.strip():
        return ()
    parts: list[str] = []
    cur: list[str] = []
    brace_depth = 0
    bracket_depth = 0
    for ch in operand_str:
        if ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth -= 1
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth -= 1
        if ch == "," and brace_depth == 0 and bracket_depth == 0:
            tok = "".join(cur).strip()
            if tok:
                parts.append(tok)
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return tuple(parts)


def _flatten_inline_asm_braces(body: str) -> list[str]:
    """Flatten PTX inline-asm `{ ... }` sub-blocks and split statements cleanly."""
    out_stmts: list[str] = []
    for raw_line in body.splitlines():
        s = raw_line.strip()
        if not s:
            continue
        # Strip outer inline-asm wrapper `{ cvt.f32.bf16 %f99, %rs2;}`
        if s.startswith("{") and s.endswith("}"):
            s = s[1:-1].strip()
        # Handle multi-statement inline lines like `.reg .b16 tmp; mov.b32 {tmp, %rs2}, %r63;`
        # Split on `;` outside quotes.
        chunks = [c.strip() for c in s.split(";") if c.strip()]
        for chunk in chunks:
            # A label may be followed by a statement on the same line or stand alone.
            if ":" in chunk and not chunk.startswith(".") and _LABEL_RE.match(chunk.split()[0]):
                lbl_tok, *rest = chunk.split(None, 1)
                out_stmts.append(lbl_tok)
                if rest and rest[0].strip():
                    out_stmts.append(rest[0].strip())
            else:
                out_stmts.append(chunk)
    return out_stmts


def _build_blocks(instrs: tuple[PtxInstr, ...]) -> tuple[PtxBasicBlock, ...]:
    blocks: list[PtxBasicBlock] = []
    cur_label = "__entry__"
    cur_list: list[PtxInstr] = []
    for ins in instrs:
        if ins.label is not None:
            if cur_list or cur_label != "__entry__":
                blocks.append(PtxBasicBlock(label=cur_label, instrs=tuple(cur_list)))
            cur_label = ins.label
            cur_list = []
        else:
            cur_list.append(ins)
    blocks.append(PtxBasicBlock(label=cur_label, instrs=tuple(cur_list)))
    return tuple(blocks)


def _parse_body_statements(
    stmts: Iterable[str],
    reg_widths: dict[str, int],
) -> tuple[PtxInstr, ...]:
    instrs: list[PtxInstr] = []
    idx = 0
    for stmt in stmts:
        if not stmt or stmt in ("{", "}"):
            continue
        if stmt.startswith("."):
            m_reg = _REG_DECL_RE.match(stmt)
            if m_reg:
                ptype, prefix, count_s = m_reg.group(1), m_reg.group(2), m_reg.group(3)
                width = _ptx_type_width(ptype)
                reg_widths[prefix] = width
                if count_s is not None:
                    for k in range(int(count_s)):
                        reg_widths[f"{prefix}{k}"] = width
            # Skip `.shared`, `.local`, `.pragma`, `.loc`, `.align`, `.reg` directives.
            continue
        m_lbl = _LABEL_RE.match(stmt)
        if m_lbl:
            instrs.append(
                PtxInstr(
                    index=idx,
                    raw=stmt,
                    opcode="LABEL",
                    operands=(),
                    label=m_lbl.group(1),
                )
            )
            idx += 1
            continue
        guard_pred: str | None = None
        guard_negated = False
        work = stmt
        m_guard = _GUARD_RE.match(work)
        if m_guard:
            guard_negated = m_guard.group(1) == "!"
            guard_pred = m_guard.group(2)
            work = m_guard.group(3).strip()
        parts = work.split(None, 1)
        opcode = parts[0]
        operands = _split_operands(parts[1]) if len(parts) > 1 else ()
        instrs.append(
            PtxInstr(
                index=idx,
                raw=stmt,
                opcode=opcode,
                operands=operands,
                guard_pred=guard_pred,
                guard_negated=guard_negated,
            )
        )
        idx += 1
    return tuple(instrs)


def parse_ptx_function(func_text: str) -> PtxFunction:
    """Parse a full PTX `.entry` or `.func` definition into a `PtxFunction`."""
    cleaned = _strip_comments(func_text)
    m_hdr = _ENTRY_OR_FUNC_RE.search(cleaned)
    if m_hdr is None:
        return parse_ptx_snippet(func_text)
    kind = m_hdr.group(1)
    name = m_hdr.group(2)
    brace_open = cleaned.index("{", m_hdr.end())
    brace_close = cleaned.rindex("}")
    header = cleaned[m_hdr.start() : brace_open]
    body = cleaned[brace_open + 1 : brace_close]

    params: list[PtxParam] = []
    for pm in _PARAM_DECL_RE.finditer(header):
        ptype, pname = pm.group(1), pm.group(2)
        params.append(PtxParam(name=pname, ptype=ptype, width=_ptx_type_width(ptype)))

    reg_widths: dict[str, int] = {}
    stmts = _flatten_inline_asm_braces(body)
    instrs = _parse_body_statements(stmts, reg_widths)
    blocks = _build_blocks(instrs)
    return PtxFunction(
        name=name,
        kind=kind,
        params=tuple(params),
        reg_widths=reg_widths,
        instrs=instrs,
        blocks=blocks,
    )


def parse_ptx_snippet(snippet_text: str, name: str = "snippet") -> PtxFunction:
    """Parse a standalone PTX instruction/block snippet into a `PtxFunction`."""
    cleaned = _strip_comments(snippet_text)
    reg_widths: dict[str, int] = {}
    stmts = _flatten_inline_asm_braces(cleaned)
    instrs = _parse_body_statements(stmts, reg_widths)
    blocks = _build_blocks(instrs)
    return PtxFunction(
        name=name,
        kind="snippet",
        params=(),
        reg_widths=reg_widths,
        instrs=instrs,
        blocks=blocks,
    )


def slice_ptx_function(
    func: PtxFunction,
    start_idx: int,
    end_idx: int,
    name: str | None = None,
) -> PtxFunction:
    """Slice instructions `[start_idx, end_idx)` from a parsed `PtxFunction`."""
    sliced = tuple(
        replace(ins, index=i)
        for i, ins in enumerate(func.instrs[start_idx:end_idx])
    )
    return PtxFunction(
        name=name or f"{func.name}_slice_{start_idx}_{end_idx}",
        kind="snippet",
        params=func.params,
        reg_widths=dict(func.reg_widths),
        instrs=sliced,
        blocks=_build_blocks(sliced),
    )


# ---------------------------------------------------------------------------
# PTX-Level AST Mutation Engine (Stage-3 Mutation Sensitivity)
# ---------------------------------------------------------------------------


def _rebuild_func(func: PtxFunction, new_instrs: list[PtxInstr]) -> PtxFunction:
    reindexed = tuple(replace(ins, index=i) for i, ins in enumerate(new_instrs))
    return PtxFunction(
        name=f"{func.name}__mutated",
        kind=func.kind,
        params=func.params,
        reg_widths=dict(func.reg_widths),
        instrs=reindexed,
        blocks=_build_blocks(reindexed),
    )


def mutate_replace_imm(
    func: PtxFunction,
    opcode_prefix: str,
    old_imm: str,
    new_imm: str,
    occurrence: int = 0,
) -> tuple[PtxFunction, str]:
    """Mutate an immediate operand on the `occurrence`-th matching PTX instruction."""
    seen = 0
    new_list = list(func.instrs)
    for i, ins in enumerate(new_list):
        if ins.label is not None or not ins.opcode.startswith(opcode_prefix):
            continue
        if old_imm in ins.operands:
            if seen == occurrence:
                new_ops = tuple(new_imm if op == old_imm else op for op in ins.operands)
                new_raw = f"{ins.opcode} {', '.join(new_ops)}"
                new_list[i] = replace(ins, operands=new_ops, raw=new_raw)
                desc = f"PTX imm mutation @#{i}: `{' '.join(ins.raw.split())}` -> `{new_raw}`"
                return _rebuild_func(func, new_list), desc
            seen += 1
    raise ValueError(
        f"mutate_replace_imm found no match for opcode_prefix={opcode_prefix!r}, imm={old_imm!r}"
    )


def mutate_flip_setp_cmp(
    func: PtxFunction,
    old_cmp: str,
    new_cmp: str,
    occurrence: int = 0,
) -> tuple[PtxFunction, str]:
    """Mutate a `setp.<old_cmp>.*` comparator to `setp.<new_cmp>.*`."""
    seen = 0
    new_list = list(func.instrs)
    for i, ins in enumerate(new_list):
        if ins.label is not None or not ins.opcode.startswith(f"setp.{old_cmp}."):
            continue
        if seen == occurrence:
            new_op = ins.opcode.replace(f"setp.{old_cmp}.", f"setp.{new_cmp}.", 1)
            new_raw = f"{new_op} {', '.join(ins.operands)}"
            new_list[i] = replace(ins, opcode=new_op, raw=new_raw)
            desc = f"PTX predicate mutation @#{i}: `{' '.join(ins.raw.split())}` -> `{new_raw}`"
            return _rebuild_func(func, new_list), desc
        seen += 1
    raise ValueError(f"mutate_flip_setp_cmp found no match for setp.{old_cmp}.*")


def mutate_swap_selp_operands(
    func: PtxFunction,
    occurrence: int = 0,
) -> tuple[PtxFunction, str]:
    """Swap the true/false source operands of a `selp.*` instruction."""
    seen = 0
    new_list = list(func.instrs)
    for i, ins in enumerate(new_list):
        if ins.label is not None or not ins.opcode.startswith("selp."):
            continue
        if seen == occurrence:
            dst, a, b, pred = ins.operands
            new_ops = (dst, b, a, pred)
            new_raw = f"{ins.opcode} {', '.join(new_ops)}"
            new_list[i] = replace(ins, operands=new_ops, raw=new_raw)
            desc = f"PTX selp swap @#{i}: `{' '.join(ins.raw.split())}` -> `{new_raw}`"
            return _rebuild_func(func, new_list), desc
        seen += 1
    raise ValueError("mutate_swap_selp_operands found no selp.* instruction")


def mutate_drop_selp_guard(
    func: PtxFunction,
    pred_reg: str | None = None,
) -> tuple[PtxFunction, str]:
    """Replace all `selp.* dst, a, b, pred` (optionally filtered by `pred_reg`) with `mov.* dst, a`."""
    new_list = list(func.instrs)
    changes: list[str] = []
    for i, ins in enumerate(new_list):
        if ins.label is not None or not ins.opcode.startswith("selp."):
            continue
        dst, a, _b, pred = ins.operands
        if pred_reg is not None and pred != pred_reg:
            continue
        ty = ins.opcode.split(".", 1)[1]
        new_op = f"mov.{ty}"
        new_ops = (dst, a)
        new_raw = f"{new_op} {dst}, {a}"
        new_list[i] = replace(ins, opcode=new_op, operands=new_ops, raw=new_raw)
        changes.append(f"`{' '.join(ins.raw.split())}` -> `{new_raw}`")
    if not changes:
        raise ValueError(f"mutate_drop_selp_guard found no selp.* matching pred={pred_reg!r}")
    return _rebuild_func(func, new_list), "PTX drop selp guard: " + "; ".join(changes)


def mutate_replace_op_with_mov(
    func: PtxFunction,
    opcode_prefix: str,
    src_index: int = 0,
    occurrence: int = 0,
) -> tuple[PtxFunction, str]:
    """Replace an instruction with `mov.<type> dst, src[src_index]` (e.g., drop `+0.0` fold)."""
    seen = 0
    new_list = list(func.instrs)
    for i, ins in enumerate(new_list):
        if ins.label is not None or not ins.opcode.startswith(opcode_prefix):
            continue
        if seen == occurrence:
            dst = ins.operands[0]
            src = ins.operands[1 + src_index]
            ty = ins.modifiers[-1] if ins.modifiers else "b32"
            new_op = f"mov.{ty}"
            new_raw = f"{new_op} {dst}, {src}"
            new_list[i] = replace(ins, opcode=new_op, operands=(dst, src), raw=new_raw)
            desc = f"PTX drop op @#{i}: `{' '.join(ins.raw.split())}` -> `{new_raw}`"
            return _rebuild_func(func, new_list), desc
        seen += 1
    raise ValueError(f"mutate_replace_op_with_mov found no match for {opcode_prefix!r}")


def mutate_demote_mul_wide_to_lo(
    func: PtxFunction,
    occurrence: int = 0,
) -> tuple[PtxFunction, str]:
    """Demote `mul.wide.u32 %rd, %a, %b` into 32-bit truncating `mul.lo.u32` + `cvt.u64.u32`."""
    seen = 0
    new_list: list[PtxInstr] = []
    mutated_desc: str | None = None
    for i, ins in enumerate(func.instrs):
        if (
            mutated_desc is None
            and ins.label is None
            and ins.opcode in ("mul.wide.u32", "mul.wide.s32")
        ):
            if seen == occurrence:
                dst, a, b = ins.operands
                signed = ins.opcode.endswith("s32")
                tmp = "%r__mut_trunc32"
                mul_op = "mul.lo.s32" if signed else "mul.lo.u32"
                cvt_op = "cvt.s64.s32" if signed else "cvt.u64.u32"
                ins1 = PtxInstr(
                    index=i,
                    raw=f"{mul_op} {tmp}, {a}, {b}",
                    opcode=mul_op,
                    operands=(tmp, a, b),
                    guard_pred=ins.guard_pred,
                    guard_negated=ins.guard_negated,
                )
                ins2 = PtxInstr(
                    index=i,
                    raw=f"{cvt_op} {dst}, {tmp}",
                    opcode=cvt_op,
                    operands=(dst, tmp),
                    guard_pred=ins.guard_pred,
                    guard_negated=ins.guard_negated,
                )
                new_list.extend([ins1, ins2])
                mutated_desc = (
                    f"PTX demote 64-bit wide mul @#{i}: `{' '.join(ins.raw.split())}` -> "
                    f"`{ins1.raw}; {ins2.raw}`"
                )
                continue
            seen += 1
        new_list.append(ins)
    if mutated_desc is None:
        raise ValueError("mutate_demote_mul_wide_to_lo found no mul.wide.{u32,s32}")
    mut_func = _rebuild_func(func, new_list)
    mut_func.reg_widths["%r__mut_trunc32"] = 32
    return mut_func, mutated_desc


# ---------------------------------------------------------------------------
# Exact IEEE-754 FP32 / FTZ / BF16 / FP8-E4M3 Z3 Helpers
# ---------------------------------------------------------------------------


def bv32_is_subnormal(b: z3.BitVecRef) -> z3.BoolRef:
    exp = z3.Extract(30, 23, b)
    mant = z3.Extract(22, 0, b)
    return z3.And(exp == z3.BitVecVal(0, 8), mant != z3.BitVecVal(0, 23))


def bv32_is_zero(b: z3.BitVecRef) -> z3.BoolRef:
    return z3.Extract(30, 0, b) == z3.BitVecVal(0, 31)


def bv32_is_inf(b: z3.BitVecRef) -> z3.BoolRef:
    return z3.And(
        z3.Extract(30, 23, b) == z3.BitVecVal(0xFF, 8),
        z3.Extract(22, 0, b) == z3.BitVecVal(0, 23),
    )


def bv32_is_nan(b: z3.BitVecRef) -> z3.BoolRef:
    return z3.And(
        z3.Extract(30, 23, b) == z3.BitVecVal(0xFF, 8),
        z3.Extract(22, 0, b) != z3.BitVecVal(0, 23),
    )


def bv32_is_finite(b: z3.BitVecRef) -> z3.BoolRef:
    return z3.Extract(30, 23, b) != z3.BitVecVal(0xFF, 8)


def bv32_ftz(b: z3.BitVecRef) -> z3.BitVecRef:
    """NVIDIA PTX `.ftz` flush-to-zero: maps f32 subnormals to sign-preserving zero."""
    sign = z3.Extract(31, 31, b)
    return z3.If(bv32_is_subnormal(b), z3.Concat(sign, z3.BitVecVal(0, 31)), b)


def fp32_from_bv(b: z3.BitVecRef) -> z3.FPRef:
    return z3.fpBVToFP(b, z3.Float32())


def bv_from_fp32(f: z3.FPRef) -> z3.BitVecRef:
    return z3.fpToIEEEBV(f)


def bv32_to_bf16_rn(b: z3.BitVecRef) -> z3.BitVecRef:
    """Exact IEEE-754 RNE conversion `cvt.rn.bf16.f32`."""
    is_nan = bv32_is_nan(b)
    lsb = (z3.LShR(b, 16)) & z3.BitVecVal(1, 32)
    rounded = b + z3.BitVecVal(0x7FFF, 32) + lsb
    top16 = z3.Extract(31, 16, rounded)
    qnan16 = z3.BitVecVal(0x7FC0, 16)
    return z3.If(is_nan, qnan16, top16)


def bv32_to_fp8_e4m3_satfinite(b: z3.BitVecRef) -> z3.BitVecRef:
    """Exact `sm_121a` `cvt.rn.satfinite.e4m3x2.f32` single-lane E4M3FN byte encoding.

    Preserves exact E4M3FN semantics:
      - NaN -> 0x7F (preserving sign bit if negative -> 0xFF; PTX emits canonical NaN 0x7F/0xFF)
      - ±0.0 -> 0x00 / 0x80
      - Saturation to ±448.0 -> 0x7E / 0xFE for any finite or infinite |x| >= 448.0
      - Normal/subnormal finite |x| < 448.0 rounded to nearest-even E4M3FN byte
    """
    sign = z3.Extract(31, 31, b)
    exp = z3.ZeroExt(4, z3.Extract(30, 23, b))  # 12-bit signed-safe
    mant = z3.Extract(22, 0, b)
    is_nan = bv32_is_nan(b)
    is_zero = bv32_is_zero(b)
    # 448.0 = 0x43E00000 => mag >= 0x43E00000 saturates to 0x7E (E4M3FN max finite = 448).
    mag = z3.Extract(30, 0, b)
    is_sat = z3.UGE(mag, z3.BitVecVal(0x43E00000, 31))
    # For normal E4M3 range: f32 exp >= 121 (unbiased >= -6 -> E4M3 exp >= 1)
    # E4M3 bias = 7, f32 bias = 127 => e4 = exp - 120.
    # Round 23-bit mantissa to 3-bit mantissa (RNE):
    mant32 = z3.ZeroExt(9, mant)
    lsb = z3.LShR(mant32, 20) & z3.BitVecVal(1, 32)
    rounded_m = mant32 + z3.BitVecVal(0x7FFFF, 32) + lsb
    carry = z3.Extract(23, 23, rounded_m)
    m3 = z3.Extract(22, 20, rounded_m)
    e4_norm = z3.Extract(3, 0, (exp - z3.BitVecVal(120, 12)) + z3.ZeroExt(11, carry))
    norm_byte = z3.Concat(sign, e4_norm, m3)
    # Subnormal E4M3 range (|x| < 2^-6, i.e. f32 exp <= 120):
    # Values < 2^-10 round to signed zero (0x00 / 0x80).
    # For 117 <= exp <= 120, shift (1.mant) right by (121 - exp) + 20 with RNE.
    shift_amt = z3.ZeroExt(20, z3.BitVecVal(121, 12) - exp)  # in [1..4] for exp in [117..120]
    sig24 = z3.BitVecVal(1 << 23, 32) | mant32
    total_shift = shift_amt + z3.BitVecVal(20, 32)
    q_sub = z3.LShR(sig24, total_shift)
    rem_mask = (z3.BitVecVal(1, 32) << total_shift) - z3.BitVecVal(1, 32)
    half = z3.BitVecVal(1, 32) << (total_shift - z3.BitVecVal(1, 32))
    rem = sig24 & rem_mask
    round_up = z3.Or(z3.UGT(rem, half), z3.And(rem == half, (q_sub & z3.BitVecVal(1, 32)) != 0))
    q_sub_r = q_sub + z3.If(round_up, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32))
    sub_byte = z3.Concat(sign, z3.Extract(6, 0, q_sub_r))
    underflow_zero = z3.Concat(sign, z3.BitVecVal(0, 7))
    in_sub = z3.And(z3.UGE(exp, z3.BitVecVal(117, 12)), z3.ULE(exp, z3.BitVecVal(120, 12)))
    in_norm = z3.UGE(exp, z3.BitVecVal(121, 12))
    finite_byte = z3.If(
        is_zero,
        underflow_zero,
        z3.If(is_sat, z3.Concat(sign, z3.BitVecVal(0x7E, 7)), z3.If(in_norm, norm_byte, z3.If(in_sub, sub_byte, underflow_zero))),
    )
    return z3.If(is_nan, z3.Concat(sign, z3.BitVecVal(0x7F, 7)), finite_byte)


# ---------------------------------------------------------------------------
# Guarded-CFG Symbolic Execution Engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GlobalMemAccess:
    kind: str  # "load" or "store"
    instr_index: int
    raw_instr: str
    path_cond: z3.BoolRef
    addr: z3.BitVecRef
    width_bytes: int
    reg: str
    value: z3.BitVecRef | None = None


@dataclass
class SymbolicState:
    regs: dict[str, z3.ExprRef] = field(default_factory=dict)
    shared_mem: dict[str, z3.BitVecRef] = field(default_factory=dict)
    path_cond: z3.BoolRef = field(default_factory=lambda: z3.BoolVal(True))

    def copy(self) -> SymbolicState:
        return SymbolicState(
            regs=dict(self.regs),
            shared_mem=dict(self.shared_mem),
            path_cond=self.path_cond,
        )


@dataclass
class ExecutionResult:
    function: PtxFunction
    exit_state: SymbolicState
    side_constraints: list[z3.BoolRef]
    global_accesses: list[GlobalMemAccess]
    instructions_lifted: int
    barriers_seen: int


def _z3_same(a: z3.ExprRef, b: z3.ExprRef) -> bool:
    return a.get_id() == b.get_id()


def _merge_states(incoming: list[SymbolicState]) -> SymbolicState:
    live = [st for st in incoming if not z3.is_false(st.path_cond)]
    if not live:
        live = incoming
    if len(live) == 1:
        return live[0].copy()
    pcs = [st.path_cond for st in live]
    merged_pc = z3.simplify(z3.Or(*pcs))

    all_regs: set[str] = set()
    for st in live:
        all_regs.update(st.regs.keys())
    merged_regs: dict[str, z3.ExprRef] = {}
    for r in sorted(all_regs):
        present = [(st.path_cond, st.regs[r]) for st in live if r in st.regs]
        # Start from the last present value as default, fold earlier edges with If.
        val = present[-1][1]
        for pc, v in reversed(present[:-1]):
            if not _z3_same(v, val):
                val = z3.If(pc, v, val)
        merged_regs[r] = val

    all_smem: set[str] = set()
    for st in live:
        all_smem.update(st.shared_mem.keys())
    merged_smem: dict[str, z3.BitVecRef] = {}
    for k in sorted(all_smem):
        present_s = [(st.path_cond, st.shared_mem[k]) for st in live if k in st.shared_mem]
        val_s = present_s[-1][1]
        for pc, v in reversed(present_s[:-1]):
            if not _z3_same(v, val_s):
                val_s = z3.If(pc, v, val_s)
        merged_smem[k] = val_s

    return SymbolicState(regs=merged_regs, shared_mem=merged_smem, path_cond=merged_pc)


class PtxSymbolicExecutor:
    """Path-exact forward guarded-CFG PTX -> Z3 symbolic lifter."""

    def __init__(
        self,
        func: PtxFunction,
        *,
        approx_max_ulp: int = 2,
        special_regs: dict[str, z3.ExprRef] | None = None,
        params: dict[str, z3.ExprRef] | None = None,
        init_regs: dict[str, z3.ExprRef] | None = None,
        init_shared: dict[str, z3.BitVecRef] | None = None,
        global_load_hook: Callable[[z3.BitVecRef, int, int], z3.BitVecRef] | None = None,
    ) -> None:
        self.func = func
        self.approx_max_ulp = approx_max_ulp
        self.special_regs = dict(special_regs or {})
        self.params = dict(params or {})
        self.init_regs = dict(init_regs or {})
        self.init_shared = dict(init_shared or {})
        self.global_load_hook = global_load_hook
        self._fresh_counter = 0
        self.side_constraints: list[z3.BoolRef] = []
        self.global_accesses: list[GlobalMemAccess] = []
        self.instructions_lifted = 0
        self.barriers_seen = 0
        self._sym_addrs: dict[str, z3.BitVecRef] = {}

    def _fresh_bv(self, prefix: str, width: int) -> z3.BitVecRef:
        self._fresh_counter += 1
        return z3.BitVec(f"{prefix}_{self._fresh_counter}", width)

    def _fresh_bool(self, prefix: str) -> z3.BoolRef:
        self._fresh_counter += 1
        return z3.Bool(f"{prefix}_{self._fresh_counter}")

    def _reg_width(self, reg: str) -> int:
        if reg in self.func.reg_widths:
            return self.func.reg_widths[reg]
        return _reg_prefix_default_width(reg)

    def _get_symbol_addr(self, sym: str, width: int) -> z3.BitVecRef:
        key = f"{sym}:{width}"
        if key not in self._sym_addrs:
            self._sym_addrs[key] = z3.BitVec(f"sym_{sym}", width)
        return self._sym_addrs[key]

    def _read_operand(self, state: SymbolicState, op: str, expected_width: int) -> z3.ExprRef:
        op = op.strip()
        # Hex f32 literal `0f3F800000`
        m_f32 = _HEX_F32_RE.match(op)
        if m_f32:
            return z3.BitVecVal(int(m_f32.group(1), 16), 32)
        m_f64 = _HEX_F64_RE.match(op)
        if m_f64:
            return z3.BitVecVal(int(m_f64.group(1), 16), 64)
        # Integer literal
        if _INT_LIT_RE.match(op):
            s = op.rstrip("uU")
            val = int(s, 0)
            if expected_width == 1:
                return z3.BoolVal(val != 0)
            mask = (1 << expected_width) - 1
            return z3.BitVecVal(val & mask, expected_width)
        # Special PTX register (`%ctaid.x`, `%tid.x`, ...)
        if op in self.special_regs:
            return self.special_regs[op]
        if op.startswith(("%ctaid.", "%tid.", "%ntid.", "%nctaid.", "%laneid", "%warpid")):
            sym = z3.BitVec(op.lstrip("%").replace(".", "_"), 32)
            self.special_regs[op] = sym
            return sym
        # General register
        if op.startswith("%"):
            if op in state.regs:
                val = state.regs[op]
                if expected_width == 1 and z3.is_bool(val):
                    return val
                if z3.is_bv(val):
                    return self._coerce_bv(val, expected_width, signed=False)
                return val
            # Uninitialized live-in register -> fresh symbolic input
            w = self._reg_width(op) if expected_width <= 0 else expected_width
            if op.startswith("%p") or w == 1:
                b = z3.Bool(f"in_{op.lstrip('%')}")
                state.regs[op] = b
                return b
            bv = z3.BitVec(f"in_{op.lstrip('%')}", w)
            state.regs[op] = bv
            return bv
        # Named shared symbol (e.g., `_ZZ12transpose_u8E4tile`)
        return self._get_symbol_addr(op, expected_width if expected_width > 1 else 32)

    @staticmethod
    def _coerce_bv(val: z3.BitVecRef, width: int, *, signed: bool = False) -> z3.BitVecRef:
        cur = val.size()
        if cur == width:
            return val
        if cur < width:
            return z3.SignExt(width - cur, val) if signed else z3.ZeroExt(width - cur, val)
        return z3.Extract(width - 1, 0, val)

    def _write_reg(
        self,
        state: SymbolicState,
        reg: str,
        val: z3.ExprRef,
        guard: z3.BoolRef | None,
    ) -> None:
        if reg == "_" or reg == "tmp":
            return
        if guard is None:
            state.regs[reg] = val
            return
        if reg in state.regs:
            prev = state.regs[reg]
        else:
            prev = z3.BoolVal(False) if z3.is_bool(val) else z3.BitVecVal(0, val.size())
        state.regs[reg] = z3.If(guard, val, prev)

    def _eval_mem_addr(self, state: SymbolicState, mem_op: str, addr_width: int) -> tuple[str, z3.BitVecRef]:
        m = _MEM_OPERAND_RE.match(mem_op.strip())
        if not m:
            raise ValueError(f"Invalid PTX memory operand: {mem_op!r}")
        inner = m.group(1).strip()
        m_off = _MEM_OFFSET_RE.match(inner)
        if m_off:
            base_tok, off_tok = m_off.group(1), m_off.group(2)
            off = int(off_tok, 0)
            base_expr = self._read_operand(state, base_tok, addr_width)
            assert z3.is_bv(base_expr)
            base_bv = self._coerce_bv(base_expr, addr_width)
            addr_bv = base_bv + z3.BitVecVal(off & ((1 << addr_width) - 1), addr_width)
            return f"{base_tok}+{off}", addr_bv
        base_expr = self._read_operand(state, inner, addr_width)
        assert z3.is_bv(base_expr)
        return inner, self._coerce_bv(base_expr, addr_width)

    def _approx_perturb(self, exact_bv: z3.BitVecRef, ftz: bool, tag: str) -> z3.BitVecRef:
        """Sound PTX ISA `±approx_max_ulp` perturbation for `div.approx`/`rcp.approx`."""
        if self.approx_max_ulp <= 0:
            return bv32_ftz(exact_bv) if ftz else exact_bv
        d = self._fresh_bv(f"ulp_{tag}", 32)
        self.side_constraints.append(z3.And(d >= -self.approx_max_ulp, d <= self.approx_max_ulp))
        sign = z3.Extract(31, 31, exact_bv)
        mag = z3.ZeroExt(1, z3.Extract(30, 0, exact_bv))
        pert = mag + d
        pert_clamped = z3.If(
            pert < 0,
            z3.BitVecVal(0, 32),
            z3.If(
                z3.UGT(pert, z3.BitVecVal(0x7F800000, 32)),
                z3.BitVecVal(0x7F800000, 32),
                pert,
            ),
        )
        res_raw = z3.Concat(sign, z3.Extract(30, 0, pert_clamped))
        res_norm = bv32_ftz(res_raw) if ftz else res_raw
        is_fin_nz = z3.And(bv32_is_finite(exact_bv), z3.Not(bv32_is_zero(exact_bv)))
        exact_out = bv32_ftz(exact_bv) if ftz else exact_bv
        return z3.If(is_fin_nz, res_norm, exact_out)

    @staticmethod
    def _ptx_shl(a: z3.BitVecRef, sh: z3.BitVecRef) -> z3.BitVecRef:
        w = a.size()
        sh_w = z3.ZeroExt(w - sh.size(), sh) if sh.size() < w else z3.Extract(w - 1, 0, sh)
        return z3.If(z3.UGE(sh_w, z3.BitVecVal(w, w)), z3.BitVecVal(0, w), a << sh_w)

    @staticmethod
    def _ptx_shr(a: z3.BitVecRef, sh: z3.BitVecRef, *, signed: bool) -> z3.BitVecRef:
        w = a.size()
        sh_w = z3.ZeroExt(w - sh.size(), sh) if sh.size() < w else z3.Extract(w - 1, 0, sh)
        if signed:
            sign_fill = z3.If(a < 0, z3.BitVecVal(-1, w), z3.BitVecVal(0, w))
            return z3.If(z3.UGE(sh_w, z3.BitVecVal(w, w)), sign_fill, a >> sh_w)
        return z3.If(z3.UGE(sh_w, z3.BitVecVal(w, w)), z3.BitVecVal(0, w), z3.LShR(a, sh_w))

    def _eval_fp_cmp(self, cmp_op: str, a_bv: z3.BitVecRef, b_bv: z3.BitVecRef, ftz: bool) -> z3.BoolRef:
        a = fp32_from_bv(bv32_ftz(a_bv) if ftz else a_bv)
        b = fp32_from_bv(bv32_ftz(b_bv) if ftz else b_bv)
        unord = z3.Or(z3.fpIsNaN(a), z3.fpIsNaN(b))
        if cmp_op == "eq":
            return z3.fpEQ(a, b)
        if cmp_op == "ne":
            return z3.And(z3.Not(unord), z3.Not(z3.fpEQ(a, b)))
        if cmp_op == "lt":
            return z3.fpLT(a, b)
        if cmp_op == "le":
            return z3.fpLEQ(a, b)
        if cmp_op == "gt":
            return z3.fpGT(a, b)
        if cmp_op == "ge":
            return z3.fpGEQ(a, b)
        if cmp_op == "num":
            return z3.Not(unord)
        if cmp_op == "nan":
            return unord
        if cmp_op == "equ":
            return z3.Or(unord, z3.fpEQ(a, b))
        if cmp_op == "neu":
            return z3.Or(unord, z3.Not(z3.fpEQ(a, b)))
        if cmp_op == "ltu":
            return z3.Or(unord, z3.fpLT(a, b))
        if cmp_op == "leu":
            return z3.Or(unord, z3.fpLEQ(a, b))
        if cmp_op == "gtu":
            return z3.Or(unord, z3.fpGT(a, b))
        if cmp_op == "geu":
            return z3.Or(unord, z3.fpGEQ(a, b))
        raise NotImplementedError(f"Unsupported FP setp comparator: {cmp_op}")

    def _eval_int_cmp(
        self, cmp_op: str, a: z3.BitVecRef, b: z3.BitVecRef, *, signed: bool
    ) -> z3.BoolRef:
        if cmp_op == "eq":
            return a == b
        if cmp_op == "ne":
            return a != b
        if cmp_op in ("lo", "lt"):
            return (a < b) if (signed and cmp_op == "lt") else z3.ULT(a, b)
        if cmp_op in ("ls", "le"):
            return (a <= b) if (signed and cmp_op == "le") else z3.ULE(a, b)
        if cmp_op in ("hi", "gt"):
            return (a > b) if (signed and cmp_op == "gt") else z3.UGT(a, b)
        if cmp_op in ("hs", "ge"):
            return (a >= b) if (signed and cmp_op == "ge") else z3.UGE(a, b)
        raise NotImplementedError(f"Unsupported integer setp comparator: {cmp_op}")

    def _exec_instr(
        self,
        state: SymbolicState,
        ins: PtxInstr,
        merge_target: Callable[[str, SymbolicState], None],
        merge_exit: Callable[[SymbolicState], None],
    ) -> bool:
        """Execute one PTX instruction in `state`. Returns False if fallthrough terminates."""
        self.instructions_lifted += 1
        guard: z3.BoolRef | None = None
        if ins.guard_pred is not None:
            p = self._read_operand(state, ins.guard_pred, 1)
            assert z3.is_bool(p)
            guard = z3.Not(p) if ins.guard_negated else p

        base = ins.base_op
        mods = ins.modifiers
        ops = ins.operands
        ftz = "ftz" in mods
        ty = mods[-1] if mods else "b32"
        width = _ptx_type_width(ty) if ty not in ("uni", "sync") else 32
        is_f32 = ty == "f32"
        is_signed = ty.startswith("s")

        # --- Control Flow ---
        if base == "bra":
            target = ops[0].strip()
            if guard is None:
                merge_target(target, state)
                return False
            taken = state.copy()
            taken.path_cond = z3.simplify(z3.And(state.path_cond, guard))
            merge_target(target, taken)
            state.path_cond = z3.simplify(z3.And(state.path_cond, z3.Not(guard)))
            return True

        if base == "ret":
            if guard is None:
                merge_exit(state)
                return False
            ret_st = state.copy()
            ret_st.path_cond = z3.simplify(z3.And(state.path_cond, guard))
            merge_exit(ret_st)
            state.path_cond = z3.simplify(z3.And(state.path_cond, z3.Not(guard)))
            return True

        if base in ("bar", "membar", "fence"):
            self.barriers_seen += 1
            return True

        # --- Memory Loads & Stores ---
        if base == "ld":
            space = mods[0] if mods else "global"
            dst = ops[0]
            mem_op = ops[1]
            if space == "param":
                m = _MEM_OPERAND_RE.match(mem_op)
                if not m:
                    raise ValueError(f"Bad ld.param operand: {mem_op}")
                pname = m.group(1).strip()
                if pname in self.params:
                    val = self.params[pname]
                else:
                    val = z3.BitVec(pname, width)
                    self.params[pname] = val
                self._write_reg(state, dst, self._coerce_bv(val, max(width, self._reg_width(dst))), guard)
                return True
            if space == "shared":
                key, _addr = self._eval_mem_addr(state, mem_op, 32)
                if key in state.shared_mem:
                    val = state.shared_mem[key]
                else:
                    val = self._fresh_bv(f"smem_{key}", width)
                    state.shared_mem[key] = val
                dst_w = max(width, self._reg_width(dst))
                self._write_reg(state, dst, self._coerce_bv(val, dst_w, signed=is_signed), guard)
                return True
            # Global / generic load
            _key, addr = self._eval_mem_addr(state, mem_op, 64)
            eff_pc = z3.simplify(z3.And(state.path_cond, guard)) if guard is not None else state.path_cond
            width_bytes = max(1, width // 8)
            if self.global_load_hook is not None:
                loaded = self.global_load_hook(addr, width_bytes, ins.index)
            else:
                loaded = self._fresh_bv(f"gld_{ins.index}", width)
            dst_w = max(width, self._reg_width(dst))
            coerced = self._coerce_bv(loaded, dst_w, signed=is_signed)
            self._write_reg(state, dst, coerced, guard)
            self.global_accesses.append(
                GlobalMemAccess(
                    kind="load",
                    instr_index=ins.index,
                    raw_instr=ins.raw,
                    path_cond=eff_pc,
                    addr=addr,
                    width_bytes=width_bytes,
                    reg=dst,
                    value=coerced,
                )
            )
            return True

        if base == "st":
            space = mods[0] if mods else "global"
            mem_op, src_op = ops[0], ops[1]
            val = self._read_operand(state, src_op, width)
            assert z3.is_bv(val)
            val_sized = self._coerce_bv(val, width)
            if space == "shared":
                key, _addr = self._eval_mem_addr(state, mem_op, 32)
                if guard is not None and key in state.shared_mem:
                    state.shared_mem[key] = z3.If(guard, val_sized, state.shared_mem[key])
                else:
                    state.shared_mem[key] = val_sized
                return True
            _key, addr = self._eval_mem_addr(state, mem_op, 64)
            eff_pc = z3.simplify(z3.And(state.path_cond, guard)) if guard is not None else state.path_cond
            self.global_accesses.append(
                GlobalMemAccess(
                    kind="store",
                    instr_index=ins.index,
                    raw_instr=ins.raw,
                    path_cond=eff_pc,
                    addr=addr,
                    width_bytes=max(1, width // 8),
                    reg=src_op,
                    value=val_sized,
                )
            )
            return True

        # --- Moves & Address Conversion ---
        if base == "cvta":
            dst, src = ops[0], ops[1]
            val = self._read_operand(state, src, width)
            self._write_reg(state, dst, val, guard)
            return True

        if base == "mov":
            dst, src = ops[0], ops[1]
            # Vector unpack: `mov.b32 {r_lo, r_hi}, %r63`
            if dst.startswith("{") and dst.endswith("}"):
                parts = [p.strip() for p in dst[1:-1].split(",")]
                v = self._read_operand(state, src, width)
                assert z3.is_bv(v)
                part_w = width // len(parts)
                for idx_p, reg_p in enumerate(parts):
                    slice_v = z3.Extract((idx_p + 1) * part_w - 1, idx_p * part_w, v)
                    self._write_reg(state, reg_p, slice_v, guard)
                return True
            # Vector pack: `mov.b32 %r, {a, b}`
            if src.startswith("{") and src.endswith("}"):
                parts = [p.strip() for p in src[1:-1].split(",")]
                part_w = width // len(parts)
                bvs = [self._read_operand(state, p, part_w) for p in parts]
                packed = z3.Concat(*reversed(bvs))
                self._write_reg(state, dst, packed, guard)
                return True
            val = self._read_operand(state, src, width)
            self._write_reg(state, dst, val, guard)
            return True

        # --- Bitwise & Predicate Logic ---
        if base in ("and", "or", "xor"):
            dst, a_op, b_op = ops[0], ops[1], ops[2]
            if ty == "pred":
                a = self._read_operand(state, a_op, 1)
                b = self._read_operand(state, b_op, 1)
                res_p = z3.And(a, b) if base == "and" else (z3.Or(a, b) if base == "or" else z3.Xor(a, b))
                self._write_reg(state, dst, res_p, guard)
                return True
            a = self._read_operand(state, a_op, width)
            b = self._read_operand(state, b_op, width)
            res = (a & b) if base == "and" else ((a | b) if base == "or" else (a ^ b))
            self._write_reg(state, dst, res, guard)
            return True

        if base == "not":
            dst, a_op = ops[0], ops[1]
            if ty == "pred":
                a = self._read_operand(state, a_op, 1)
                self._write_reg(state, dst, z3.Not(a), guard)
                return True
            a = self._read_operand(state, a_op, width)
            self._write_reg(state, dst, ~a, guard)
            return True

        # --- Shifts & Bitfield Ops ---
        if base == "shl":
            dst, a_op, sh_op = ops[0], ops[1], ops[2]
            a = self._read_operand(state, a_op, width)
            sh = self._read_operand(state, sh_op, 32)
            self._write_reg(state, dst, self._ptx_shl(a, sh), guard)
            return True

        if base == "shr":
            dst, a_op, sh_op = ops[0], ops[1], ops[2]
            a = self._read_operand(state, a_op, width)
            sh = self._read_operand(state, sh_op, 32)
            self._write_reg(state, dst, self._ptx_shr(a, sh, signed=is_signed), guard)
            return True

        if base == "bfe":
            dst, a_op, pos_op, len_op = ops[0], ops[1], ops[2], ops[3]
            a = self._read_operand(state, a_op, width)
            pos = self._read_operand(state, pos_op, 32) & z3.BitVecVal(0xFF, 32)
            blen = self._read_operand(state, len_op, 32) & z3.BitVecVal(0xFF, 32)
            shifted = self._ptx_shr(a, pos, signed=False)
            w_bv = z3.BitVecVal(width, width)
            blen_w = self._coerce_bv(blen, width)
            mask = z3.If(
                z3.UGE(blen_w, w_bv),
                z3.BitVecVal(-1, width),
                (z3.BitVecVal(1, width) << blen_w) - z3.BitVecVal(1, width),
            )
            extracted = shifted & mask
            if is_signed:
                # Sign-extend from bit (blen - 1)
                sign_shift = z3.If(
                    z3.Or(blen_w == 0, z3.UGE(blen_w, w_bv)),
                    z3.BitVecVal(0, width),
                    w_bv - blen_w,
                )
                extracted = z3.If(
                    blen_w == 0,
                    z3.BitVecVal(0, width),
                    (extracted << sign_shift) >> sign_shift,
                )
            self._write_reg(state, dst, extracted, guard)
            return True

        if base == "bfi":
            dst, f_op, b_op, pos_op, len_op = ops[0], ops[1], ops[2], ops[3], ops[4]
            f = self._read_operand(state, f_op, width)
            b = self._read_operand(state, b_op, width)
            pos = self._coerce_bv(self._read_operand(state, pos_op, 32) & z3.BitVecVal(0xFF, 32), width)
            blen = self._coerce_bv(self._read_operand(state, len_op, 32) & z3.BitVecVal(0xFF, 32), width)
            w_bv = z3.BitVecVal(width, width)
            raw_mask = z3.If(
                z3.UGE(blen, w_bv),
                z3.BitVecVal(-1, width),
                (z3.BitVecVal(1, width) << blen) - z3.BitVecVal(1, width),
            )
            field_mask = self._ptx_shl(raw_mask, pos)
            inserted = self._ptx_shl(f & raw_mask, pos)
            self._write_reg(state, dst, (b & ~field_mask) | inserted, guard)
            return True

        if base == "prmt":
            dst, a_op, b_op, sel_op = ops[0], ops[1], ops[2], ops[3]
            a = self._read_operand(state, a_op, 32)
            b = self._read_operand(state, b_op, 32)
            sel = self._read_operand(state, sel_op, 32)
            src_bytes = [z3.Extract(8 * k + 7, 8 * k, a) for k in range(4)] + [
                z3.Extract(8 * k + 7, 8 * k, b) for k in range(4)
            ]
            out_bytes: list[z3.BitVecRef] = []
            for k in range(4):
                nib = z3.Extract(4 * k + 3, 4 * k, sel)
                idx3 = z3.Extract(2, 0, nib)
                sign_mode = z3.Extract(3, 3, nib) == z3.BitVecVal(1, 1)
                byte_val = src_bytes[7]
                for j in range(6, -1, -1):
                    byte_val = z3.If(idx3 == z3.BitVecVal(j, 3), src_bytes[j], byte_val)
                sign_ext_byte = z3.If(
                    z3.Extract(7, 7, byte_val) == z3.BitVecVal(1, 1),
                    z3.BitVecVal(0xFF, 8),
                    z3.BitVecVal(0x00, 8),
                )
                out_bytes.append(z3.If(sign_mode, sign_ext_byte, byte_val))
            self._write_reg(state, dst, z3.Concat(*reversed(out_bytes)), guard)
            return True

        # --- Selection (`selp`) ---
        if base == "selp":
            dst, a_op, b_op, p_op = ops[0], ops[1], ops[2], ops[3]
            a = self._read_operand(state, a_op, width)
            b = self._read_operand(state, b_op, width)
            p = self._read_operand(state, p_op, 1)
            self._write_reg(state, dst, z3.If(p, a, b), guard)
            return True

        # --- Comparisons (`setp`) ---
        if base == "setp":
            # setp.<cmp>[.<boolop>][.ftz].<type> dst_p[|dst_q], a, b[, c_pred]
            cmp_op = mods[0]
            bool_op = mods[1] if len(mods) >= 3 and mods[1] in ("and", "or", "xor") else None
            dst_p = ops[0].split("|")[0].strip()
            a = self._read_operand(state, ops[1], width)
            b = self._read_operand(state, ops[2], width)
            if is_f32:
                res_p = self._eval_fp_cmp(cmp_op, a, b, ftz=ftz)
            else:
                res_p = self._eval_int_cmp(cmp_op, a, b, signed=is_signed)
            if bool_op is not None:
                c_p = self._read_operand(state, ops[3], 1)
                if bool_op == "and":
                    res_p = z3.And(res_p, c_p)
                elif bool_op == "or":
                    res_p = z3.Or(res_p, c_p)
                elif bool_op == "xor":
                    res_p = z3.Xor(res_p, c_p)
            self._write_reg(state, dst_p, res_p, guard)
            return True

        # --- Conversions (`cvt`) ---
        if base == "cvt":
            dst, src_op = ops[0], ops[1]
            # Special Blackwell FP8 packed conversion: `cvt.rn.satfinite.e4m3x2.f32 %rs, %f_hi, %f_lo`
            if "e4m3x2" in mods:
                f_hi = self._read_operand(state, ops[1], 32)
                f_lo = self._read_operand(state, ops[2], 32)
                b_hi = bv32_to_fp8_e4m3_satfinite(bv32_ftz(f_hi) if ftz else f_hi)
                b_lo = bv32_to_fp8_e4m3_satfinite(bv32_ftz(f_lo) if ftz else f_lo)
                self._write_reg(state, dst, z3.Concat(b_hi, b_lo), guard)
                return True
            dst_ty = mods[-2]
            src_ty = mods[-1]
            # BF16 <-> F32
            if dst_ty == "f32" and src_ty == "bf16":
                s16 = self._read_operand(state, src_op, 16)
                self._write_reg(state, dst, z3.Concat(s16, z3.BitVecVal(0, 16)), guard)
                return True
            if dst_ty == "bf16" and src_ty == "f32":
                s32 = self._read_operand(state, src_op, 32)
                self._write_reg(state, dst, bv32_to_bf16_rn(bv32_ftz(s32) if ftz else s32), guard)
                return True
            # Int -> F32
            if dst_ty == "f32" and src_ty[0] in ("s", "u"):
                sw = _ptx_type_width(src_ty)
                sv = self._read_operand(state, src_op, sw)
                fp = (
                    z3.fpSignedToFP(z3.RNE(), sv, z3.Float32())
                    if src_ty.startswith("s")
                    else z3.fpUnsignedToFP(z3.RNE(), sv, z3.Float32())
                )
                self._write_reg(state, dst, bv_from_fp32(fp), guard)
                return True
            # F32 -> Int
            if src_ty == "f32" and dst_ty[0] in ("s", "u"):
                dw = _ptx_type_width(dst_ty)
                sv = self._read_operand(state, src_op, 32)
                fp = fp32_from_bv(bv32_ftz(sv) if ftz else sv)
                rm = z3.RTZ() if ("rzi" in mods or "rz" in mods) else z3.RNE()
                iv = z3.fpToSBV(rm, fp, z3.BitVecSort(dw)) if dst_ty.startswith("s") else z3.fpToUBV(rm, fp, z3.BitVecSort(dw))
                self._write_reg(state, dst, iv, guard)
                return True
            # Int -> Int (zero-extend, sign-extend, or truncate)
            dw = _ptx_type_width(dst_ty)
            sw = _ptx_type_width(src_ty)
            sv = self._read_operand(state, src_op, sw)
            res = self._coerce_bv(sv, dw, signed=src_ty.startswith("s"))
            self._write_reg(state, dst, res, guard)
            return True

        # --- Floating-Point Arithmetic (`f32`) ---
        if is_f32:
            if base == "abs":
                a = self._read_operand(state, ops[1], 32)
                a_eff = bv32_ftz(a) if ftz else a
                self._write_reg(state, ops[0], a_eff & z3.BitVecVal(0x7FFFFFFF, 32), guard)
                return True
            if base == "neg":
                a = self._read_operand(state, ops[1], 32)
                a_eff = bv32_ftz(a) if ftz else a
                self._write_reg(state, ops[0], a_eff ^ z3.BitVecVal(0x80000000, 32), guard)
                return True
            if base in ("add", "sub", "mul"):
                a = self._read_operand(state, ops[1], 32)
                b = self._read_operand(state, ops[2], 32)
                af = fp32_from_bv(bv32_ftz(a) if ftz else a)
                bf = fp32_from_bv(bv32_ftz(b) if ftz else b)
                if base == "add":
                    rf = z3.fpAdd(z3.RNE(), af, bf)
                elif base == "sub":
                    rf = z3.fpSub(z3.RNE(), af, bf)
                else:
                    rf = z3.fpMul(z3.RNE(), af, bf)
                rbv = bv_from_fp32(rf)
                self._write_reg(state, ops[0], bv32_ftz(rbv) if ftz else rbv, guard)
                return True
            if base == "fma":
                a = self._read_operand(state, ops[1], 32)
                b = self._read_operand(state, ops[2], 32)
                c = self._read_operand(state, ops[3], 32)
                af = fp32_from_bv(bv32_ftz(a) if ftz else a)
                bf = fp32_from_bv(bv32_ftz(b) if ftz else b)
                cf = fp32_from_bv(bv32_ftz(c) if ftz else c)
                rbv = bv_from_fp32(z3.fpFMA(z3.RNE(), af, bf, cf))
                self._write_reg(state, ops[0], bv32_ftz(rbv) if ftz else rbv, guard)
                return True
            if base == "div":
                a = self._read_operand(state, ops[1], 32)
                b = self._read_operand(state, ops[2], 32)
                af = fp32_from_bv(bv32_ftz(a) if ftz else a)
                bf = fp32_from_bv(bv32_ftz(b) if ftz else b)
                exact_bv = bv_from_fp32(z3.fpDiv(z3.RNE(), af, bf))
                if "approx" in mods:
                    out_bv = self._approx_perturb(exact_bv, ftz=ftz, tag=f"div_{ins.index}")
                else:
                    out_bv = bv32_ftz(exact_bv) if ftz else exact_bv
                self._write_reg(state, ops[0], out_bv, guard)
                return True
            if base == "rcp":
                a = self._read_operand(state, ops[1], 32)
                af = fp32_from_bv(bv32_ftz(a) if ftz else a)
                one_f = fp32_from_bv(z3.BitVecVal(0x3F800000, 32))
                exact_bv = bv_from_fp32(z3.fpDiv(z3.RNE(), one_f, af))
                if "approx" in mods:
                    out_bv = self._approx_perturb(exact_bv, ftz=ftz, tag=f"rcp_{ins.index}")
                else:
                    out_bv = bv32_ftz(exact_bv) if ftz else exact_bv
                self._write_reg(state, ops[0], out_bv, guard)
                return True
            if base in ("min", "max"):
                a = self._read_operand(state, ops[1], 32)
                b = self._read_operand(state, ops[2], 32)
                a_e = bv32_ftz(a) if ftz else a
                b_e = bv32_ftz(b) if ftz else b
                af, bf = fp32_from_bv(a_e), fp32_from_bv(b_e)
                # PTX min/max return the non-NaN operand if only one is NaN.
                a_nan, b_nan = bv32_is_nan(a_e), bv32_is_nan(b_e)
                cmp = z3.fpLT(af, bf) if base == "min" else z3.fpGT(af, bf)
                out_bv = z3.If(
                    z3.And(a_nan, b_nan),
                    z3.BitVecVal(0x7FC00000, 32),
                    z3.If(a_nan, b_e, z3.If(b_nan, a_e, z3.If(cmp, a_e, b_e))),
                )
                self._write_reg(state, ops[0], bv32_ftz(out_bv) if ftz else out_bv, guard)
                return True
            raise NotImplementedError(f"Unsupported f32 PTX instruction: {ins.raw}")

        # --- Integer Arithmetic (`u16/s16/u32/s32/u64/s64/b*`) ---
        if base == "add":
            a = self._read_operand(state, ops[1], width)
            b = self._read_operand(state, ops[2], width)
            self._write_reg(state, ops[0], a + b, guard)
            return True

        if base == "sub":
            a = self._read_operand(state, ops[1], width)
            b = self._read_operand(state, ops[2], width)
            self._write_reg(state, ops[0], a - b, guard)
            return True

        if base == "neg":
            a = self._read_operand(state, ops[1], width)
            self._write_reg(state, ops[0], -a, guard)
            return True

        if base == "abs":
            a = self._read_operand(state, ops[1], width)
            self._write_reg(state, ops[0], z3.If(a < 0, -a, a), guard)
            return True

        if base == "min":
            a = self._read_operand(state, ops[1], width)
            b = self._read_operand(state, ops[2], width)
            cond = (a < b) if is_signed else z3.ULT(a, b)
            self._write_reg(state, ops[0], z3.If(cond, a, b), guard)
            return True

        if base == "max":
            a = self._read_operand(state, ops[1], width)
            b = self._read_operand(state, ops[2], width)
            cond = (a > b) if is_signed else z3.UGT(a, b)
            self._write_reg(state, ops[0], z3.If(cond, a, b), guard)
            return True

        if base == "mul":
            mode = mods[0] if len(mods) >= 2 else "lo"
            a = self._read_operand(state, ops[1], width)
            b = self._read_operand(state, ops[2], width)
            if mode == "lo":
                self._write_reg(state, ops[0], a * b, guard)
            elif mode == "wide":
                ext = z3.SignExt if is_signed else z3.ZeroExt
                prod = ext(width, a) * ext(width, b)
                self._write_reg(state, ops[0], prod, guard)
            elif mode == "hi":
                ext = z3.SignExt if is_signed else z3.ZeroExt
                prod = ext(width, a) * ext(width, b)
                self._write_reg(state, ops[0], z3.Extract(2 * width - 1, width, prod), guard)
            else:
                raise NotImplementedError(f"Unsupported mul mode: {ins.opcode}")
            return True

        if base == "mad":
            mode = mods[0] if len(mods) >= 2 else "lo"
            a = self._read_operand(state, ops[1], width)
            b = self._read_operand(state, ops[2], width)
            if mode == "lo":
                c = self._read_operand(state, ops[3], width)
                self._write_reg(state, ops[0], a * b + c, guard)
            elif mode == "wide":
                c = self._read_operand(state, ops[3], 2 * width)
                ext = z3.SignExt if is_signed else z3.ZeroExt
                self._write_reg(state, ops[0], ext(width, a) * ext(width, b) + c, guard)
            elif mode == "hi":
                c = self._read_operand(state, ops[3], width)
                ext = z3.SignExt if is_signed else z3.ZeroExt
                hi = z3.Extract(2 * width - 1, width, ext(width, a) * ext(width, b))
                self._write_reg(state, ops[0], hi + c, guard)
            else:
                raise NotImplementedError(f"Unsupported mad mode: {ins.opcode}")
            return True

        if base == "div":
            a = self._read_operand(state, ops[1], width)
            b = self._read_operand(state, ops[2], width)
            res = (a / b) if is_signed else z3.UDiv(a, b)
            self._write_reg(state, ops[0], res, guard)
            return True

        if base == "rem":
            a = self._read_operand(state, ops[1], width)
            b = self._read_operand(state, ops[2], width)
            res = z3.SRem(a, b) if is_signed else z3.URem(a, b)
            self._write_reg(state, ops[0], res, guard)
            return True

        raise NotImplementedError(f"Unsupported PTX instruction in symbolic lifter: {ins.raw}")

    def execute(self) -> ExecutionResult:
        """Symbolically execute the guarded-CFG PTX function in forward block order."""
        blocks = self.func.blocks
        label_to_idx = {b.label: i for i, b in enumerate(blocks)}

        # Reject back-edges explicitly so we never silently mis-handle loops.
        for b_idx, blk in enumerate(blocks):
            for ins in blk.instrs:
                if ins.base_op == "bra":
                    tgt = ins.operands[0].strip()
                    if tgt in label_to_idx and label_to_idx[tgt] <= b_idx:
                        raise ValueError(
                            f"Back-edge detected ({blk.label} -> {tgt}); "
                            "slice loop body before guarded-CFG lifting"
                        )

        init_state = SymbolicState(
            regs=dict(self.init_regs),
            shared_mem=dict(self.init_shared),
            path_cond=z3.BoolVal(True),
        )
        incoming: dict[int, list[SymbolicState]] = {0: [init_state]}
        exit_states: list[SymbolicState] = []

        def merge_target(label: str, st: SymbolicState) -> None:
            if label not in label_to_idx:
                # Branch to an external exit label outside a sliced region -> treat as exit.
                exit_states.append(st.copy())
                return
            incoming.setdefault(label_to_idx[label], []).append(st.copy())

        def merge_exit(st: SymbolicState) -> None:
            exit_states.append(st.copy())

        for b_idx, blk in enumerate(blocks):
            in_list = incoming.get(b_idx)
            if not in_list:
                continue
            state = _merge_states(in_list)
            alive = True
            for ins in blk.instrs:
                alive = self._exec_instr(state, ins, merge_target, merge_exit)
                if not alive:
                    break
            if alive:
                if b_idx + 1 < len(blocks):
                    incoming.setdefault(b_idx + 1, []).append(state)
                else:
                    exit_states.append(state)

        if not exit_states:
            raise RuntimeError(f"No reachable exit state in PTX function '{self.func.name}'")
        final_state = _merge_states(exit_states)
        return ExecutionResult(
            function=self.func,
            exit_state=final_state,
            side_constraints=list(self.side_constraints),
            global_accesses=list(self.global_accesses),
            instructions_lifted=self.instructions_lifted,
            barriers_seen=self.barriers_seen,
        )
