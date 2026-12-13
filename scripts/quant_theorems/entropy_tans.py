# SPDX-License-Identifier: AGPL-3.0-only
"""Theorem #9: 32-Lane Warp-Independent tANS Entropy Coding (R=11, L=2048)."""

from __future__ import annotations

from dataclasses import dataclass
import struct
from typing import Sequence
import numpy as np


TANS_LOG_L = 11
TANS_L = 1 << TANS_LOG_L  # 2048
TANS_NUM_SYMBOLS = 256
TANS_WARP_LANES = 32
TANS_TILE_HEADER_BYTES = 128  # 64B init_state[32] + 64B lane_byte_offsets[32]
TANS_TAIL_PAD_BYTES = 8


@dataclass(frozen=True)
class TansCodec:
    """Built tANS R=11 (L=2048) codec matching `qtip.tans_table` (`U32 [2048]`)."""

    table_u32: np.ndarray     # [2048] uint32
    freq: np.ndarray          # [256] int32 normalized counts summing to 2048
    encode_states: tuple[tuple[int, ...], ...]  # per-symbol state table indexed by (y - freq[s])


def normalize_frequencies(counts: np.ndarray, table_size: int = TANS_L) -> np.ndarray:
    """Normalize 256-symbol histogram to strictly positive integers summing to table_size."""
    c = np.asarray(counts, dtype=np.float64).reshape(TANS_NUM_SYMBOLS)
    c = np.maximum(c, 0.0)
    total = float(np.sum(c))
    if total <= 0.0:
        return np.full(TANS_NUM_SYMBOLS, table_size // TANS_NUM_SYMBOLS, dtype=np.int32)

    # Guarantee every byte 0..255 has freq >= 1 so any tile byte is encodable.
    rem = table_size - TANS_NUM_SYMBOLS
    raw = (c / total) * float(rem)
    freq = np.ones(TANS_NUM_SYMBOLS, dtype=np.int64) + np.floor(raw).astype(np.int64)
    deficit = int(table_size - int(np.sum(freq)))
    if deficit > 0:
        frac = raw - np.floor(raw)
        order = np.argsort(-frac, kind="mergesort")
        for idx in order[:deficit]:
            freq[idx] += 1
    elif deficit < 0:
        order = np.argsort(-freq, kind="mergesort")
        i = 0
        while deficit < 0:
            idx = order[i % TANS_NUM_SYMBOLS]
            if freq[idx] > 1:
                freq[idx] -= 1
                deficit += 1
            i += 1
    assert int(np.sum(freq)) == table_size
    assert int(np.min(freq)) >= 1
    return freq.astype(np.int32)


def build_tans_table(sample_bytes: np.ndarray | None = None) -> TansCodec:
    """Build 2048-entry U32 tANS decode table and encoder state inverse map."""
    if sample_bytes is None or sample_bytes.size == 0:
        counts = np.ones(TANS_NUM_SYMBOLS, dtype=np.int64)
    else:
        counts = np.bincount(np.asarray(sample_bytes, dtype=np.uint8).reshape(-1), minlength=TANS_NUM_SYMBOLS)
    freq = normalize_frequencies(counts, TANS_L)

    # Standard FSE state spread (coprime step = 1283 for L = 2048)
    step = (TANS_L >> 1) + (TANS_L >> 3) + 3
    mask = TANS_L - 1
    sym_table = np.empty(TANS_L, dtype=np.int32)
    pos = 0
    for s in range(TANS_NUM_SYMBOLS):
        f_s = int(freq[s])
        for _ in range(f_s):
            sym_table[pos] = s
            pos = (pos + step) & mask

    cumul = freq.astype(np.int32).copy()
    table_u32 = np.empty(TANS_L, dtype=np.uint32)
    enc_lists: list[list[int]] = [[] for _ in range(TANS_NUM_SYMBOLS)]

    for state in range(TANS_L):
        s = int(sym_table[state])
        y = int(cumul[s])
        cumul[s] += 1
        nb_bits = TANS_LOG_L - (y.bit_length() - 1)
        next_base = (y << nb_bits) - TANS_L
        assert 0 <= nb_bits <= TANS_LOG_L
        assert 0 <= next_base < TANS_L
        table_u32[state] = np.uint32((s & 0xFF) | ((nb_bits & 0xFF) << 8) | ((next_base & 0xFFFF) << 16))
        enc_lists[s].append(state)

    return TansCodec(
        table_u32=table_u32,
        freq=freq,
        encode_states=tuple(tuple(lst) for lst in enc_lists),
    )


def _encode_single_lane(codec: TansCodec, lane_bytes: bytes | bytearray | memoryview | np.ndarray) -> tuple[int, bytes]:
    """Encode one lane byte sequence in reverse, producing (init_state, lsb_bitstream_bytes)."""
    if isinstance(lane_bytes, (bytes, bytearray, memoryview)):
        data = bytes(lane_bytes)
    else:
        data = np.asarray(lane_bytes, dtype=np.uint8).tobytes()
    n = len(data)
    if n == 0:
        return 0, b""

    state = 0
    rev_bits: list[tuple[int, int]] = []
    freq = codec.freq
    enc_states = codec.encode_states

    for i in range(n - 1, -1, -1):
        sym = data[i]
        f = int(freq[sym])
        x_new = state + TANS_L  # in [2048, 4096)
        # Find unique nb_bits such that f <= (x_new >> nb_bits) < 2*f
        nb_bits = 0
        y = x_new
        while y >= 2 * f:
            y >>= 1
            nb_bits += 1
        bits_val = x_new & ((1 << nb_bits) - 1)
        rev_bits.append((bits_val, nb_bits))
        state = enc_states[sym][y - f]

    init_state = state
    # Pack forward-ordered bit chunks (step 0 .. n-1) LSB-first into bytes
    bitbuf = 0
    bitcnt = 0
    out = bytearray()
    for bits_val, nb_bits in reversed(rev_bits):
        if nb_bits > 0:
            bitbuf |= bits_val << bitcnt
            bitcnt += nb_bits
            while bitcnt >= 8:
                out.append(bitbuf & 0xFF)
                bitbuf >>= 8
                bitcnt -= 8
    if bitcnt > 0:
        out.append(bitbuf & 0xFF)
    return init_state, bytes(out)


def _decode_single_lane(
    table_u32: np.ndarray,
    init_state: int,
    bitstream: bytes | np.ndarray,
    num_symbols: int,
) -> bytes:
    """Decode `num_symbols` bytes from LSB-first bitstream starting at `init_state`."""
    if num_symbols == 0:
        return b""
    buf = bytes(bitstream) + b"\x00\x00\x00\x00\x00\x00\x00\x00"
    state = int(init_state)
    bit_pos = 0
    out = bytearray(num_symbols)
    for i in range(num_symbols):
        entry = int(table_u32[state])
        sym = entry & 0xFF
        nb_bits = (entry >> 8) & 0xFF
        next_base = (entry >> 16) & 0xFFFF
        out[i] = sym
        if nb_bits > 0:
            byte_idx = bit_pos >> 3
            bit_off = bit_pos & 7
            word = int.from_bytes(buf[byte_idx:byte_idx + 4], "little")
            bits = (word >> bit_off) & ((1 << nb_bits) - 1)
            bit_pos += nb_bits
        else:
            bits = 0
        state = next_base + bits
    return bytes(out)


def encode_tile_tans_32lane(codec: TansCodec, lane_streams: Sequence[bytes | np.ndarray]) -> bytes:
    """Encode 32 independent lane byte streams into 128B header + packed payloads."""
    if len(lane_streams) != TANS_WARP_LANES:
        raise ValueError(f"expected {TANS_WARP_LANES} lanes, got {len(lane_streams)}")
    init_states = [0] * TANS_WARP_LANES
    lane_offsets = [0] * TANS_WARP_LANES
    payload = bytearray()
    for lane in range(TANS_WARP_LANES):
        st, encoded = _encode_single_lane(codec, lane_streams[lane])
        init_states[lane] = st
        lane_offsets[lane] = len(payload)
        payload.extend(encoded)
    if lane_offsets[-1] > 0xFFFF or len(payload) > 0xFFFF:
        raise ValueError(f"tile compressed payload {len(payload)} exceeds u16 offset range")
    hdr = struct.pack("<32H32H", *(init_states + lane_offsets))
    return hdr + bytes(payload)


def decode_tile_tans_32lane(
    table_u32: np.ndarray,
    tile_bytes: bytes | np.ndarray,
    symbols_per_lane: int,
) -> list[bytes]:
    """Decode 32 independent lanes from a 128B-headed tANS tile."""
    raw = bytes(tile_bytes)
    if len(raw) < TANS_TILE_HEADER_BYTES:
        raise ValueError(f"tANS tile too short: {len(raw)} < {TANS_TILE_HEADER_BYTES}")
    unpacked = struct.unpack("<32H32H", raw[:TANS_TILE_HEADER_BYTES])
    init_states = unpacked[:32]
    lane_offsets = unpacked[32:]
    payload = raw[TANS_TILE_HEADER_BYTES:]
    out: list[bytes] = []
    for lane in range(TANS_WARP_LANES):
        off = lane_offsets[lane]
        end = lane_offsets[lane + 1] if lane + 1 < TANS_WARP_LANES else len(payload)
        out.append(_decode_single_lane(table_u32, init_states[lane], payload[off:end], symbols_per_lane))
    return out


def split_w13_to_warp_strip_lanes(
    w13_q: np.ndarray,
    num_experts: int,
    hidden: int,
    inter: int,
    bits_x2: int,
) -> list[list[bytes]]:
    """Split `qtip_w13_q` into `E * (I // 16) * 4` warp-strip tiles of 32 lanes each.

    Matches `qwen4_qtip_moe.cu` W13 burst/lane layout (`N_BURSTS = H // 128`).
    """
    n_blks_i = inter // 16
    k_blks_h = hidden // 16
    tile_bytes = 16 * bits_x2
    n_bursts = hidden // 128
    if n_bursts <= 0 or hidden % 128 != 0:
        raise ValueError(f"W13 warp-strip tiling requires hidden divisible by 128, got {hidden}")
    arr = np.asarray(w13_q, dtype=np.uint8).reshape(num_experts, n_blks_i, 4, n_bursts, 2, 2 * tile_bytes)
    # Reshape bursts into [N_tiles, n_bursts, 32 lanes, 2 * bits_x2 bytes]
    burst_bytes = 64 * bits_x2
    lane_bytes = 2 * bits_x2
    tiles_arr = arr.reshape(num_experts * n_blks_i * 4, n_bursts, TANS_WARP_LANES, lane_bytes)
    # Transpose to [N_tiles, 32 lanes, n_bursts * lane_bytes]
    lanes_arr = np.ascontiguousarray(tiles_arr.transpose(0, 2, 1, 3)).reshape(
        num_experts * n_blks_i * 4, TANS_WARP_LANES, n_bursts * lane_bytes
    )
    return [[lanes_arr[t, l].tobytes() for l in range(TANS_WARP_LANES)] for t in range(lanes_arr.shape[0])]


def reassemble_w13_from_warp_strip_lanes(
    decoded_tiles: Sequence[Sequence[bytes]],
    num_experts: int,
    hidden: int,
    inter: int,
    bits_x2: int,
) -> np.ndarray:
    """Inverse of `split_w13_to_warp_strip_lanes`, reconstructing exact flat `qtip_w13_q`."""
    n_blks_i = inter // 16
    n_bursts = hidden // 128
    lane_bytes = 2 * bits_x2
    n_tiles = num_experts * n_blks_i * 4
    lanes_arr = np.empty((n_tiles, TANS_WARP_LANES, n_bursts, lane_bytes), dtype=np.uint8)
    for t in range(n_tiles):
        for l in range(TANS_WARP_LANES):
            lanes_arr[t, l] = np.frombuffer(decoded_tiles[t][l], dtype=np.uint8).reshape(n_bursts, lane_bytes)
    tiles_arr = np.ascontiguousarray(lanes_arr.transpose(0, 2, 1, 3))
    return tiles_arr.reshape(-1)


def split_w2_to_warp_strip_lanes(
    w2_q: np.ndarray,
    num_experts: int,
    hidden: int,
    inter: int,
    bits_x2: int,
) -> list[list[bytes]]:
    """Split `qtip_w2_q` into `E * (H // 32)` warp-strip tiles of 32 lanes each."""
    h_blks_32 = hidden // 32
    n_bursts = inter // 32
    if n_bursts <= 0 or inter % 32 != 0:
        raise ValueError(f"W2 warp-strip tiling requires inter divisible by 32, got {inter}")
    lane_bytes = 2 * bits_x2
    tiles_arr = np.asarray(w2_q, dtype=np.uint8).reshape(
        num_experts * h_blks_32, n_bursts, TANS_WARP_LANES, lane_bytes
    )
    lanes_arr = np.ascontiguousarray(tiles_arr.transpose(0, 2, 1, 3)).reshape(
        num_experts * h_blks_32, TANS_WARP_LANES, n_bursts * lane_bytes
    )
    return [[lanes_arr[t, l].tobytes() for l in range(TANS_WARP_LANES)] for t in range(lanes_arr.shape[0])]


def reassemble_w2_from_warp_strip_lanes(
    decoded_tiles: Sequence[Sequence[bytes]],
    num_experts: int,
    hidden: int,
    inter: int,
    bits_x2: int,
) -> np.ndarray:
    """Inverse of `split_w2_to_warp_strip_lanes`, reconstructing exact flat `qtip_w2_q`."""
    h_blks_32 = hidden // 32
    n_bursts = inter // 32
    lane_bytes = 2 * bits_x2
    n_tiles = num_experts * h_blks_32
    lanes_arr = np.empty((n_tiles, TANS_WARP_LANES, n_bursts, lane_bytes), dtype=np.uint8)
    for t in range(n_tiles):
        for l in range(TANS_WARP_LANES):
            lanes_arr[t, l] = np.frombuffer(decoded_tiles[t][l], dtype=np.uint8).reshape(n_bursts, lane_bytes)
    return np.ascontiguousarray(lanes_arr.transpose(0, 2, 1, 3)).reshape(-1)


def pack_tans_stream_from_tiles(
    codec: TansCodec,
    tile_lanes: Sequence[Sequence[bytes | np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Encode warp-strip tiles into `(tans_bytes_u8, tans_offsets_u32)` with 8B zero tail pad."""
    n_tiles = len(tile_lanes)
    offsets = np.zeros(n_tiles + 1, dtype=np.uint32)
    chunks: list[bytes] = []
    cur = 0
    for t, lanes in enumerate(tile_lanes):
        enc = encode_tile_tans_32lane(codec, lanes)
        chunks.append(enc)
        cur += len(enc)
        offsets[t + 1] = np.uint32(cur)
    stream = bytearray().join(chunks) + (b"\x00" * TANS_TAIL_PAD_BYTES)
    return np.frombuffer(stream, dtype=np.uint8).copy(), offsets


def pack_tans_layer_tensors(
    codec: TansCodec,
    layer_prefix: str,
    w13_q: np.ndarray,
    w2_q: np.ndarray,
    num_experts: int,
    hidden: int,
    inter: int,
    bits_x2: int,
) -> dict[str, np.ndarray]:
    """Pack `{lp}.mlp.experts.qtip_w{13,2}_tans` and `_tans_offsets` matching SPEC.md #9."""
    w13_tiles = split_w13_to_warp_strip_lanes(w13_q, num_experts, hidden, inter, bits_x2)
    w2_tiles = split_w2_to_warp_strip_lanes(w2_q, num_experts, hidden, inter, bits_x2)
    w13_tans, w13_offs = pack_tans_stream_from_tiles(codec, w13_tiles)
    w2_tans, w2_offs = pack_tans_stream_from_tiles(codec, w2_tiles)
    return {
        f"{layer_prefix}.mlp.experts.qtip_w13_tans": w13_tans,
        f"{layer_prefix}.mlp.experts.qtip_w13_tans_offsets": w13_offs,
        f"{layer_prefix}.mlp.experts.qtip_w2_tans": w2_tans,
        f"{layer_prefix}.mlp.experts.qtip_w2_tans_offsets": w2_offs,
    }
