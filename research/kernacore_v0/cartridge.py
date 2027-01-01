"""K-Cartridge tiers + SENSE 5-trit / int4 compact storage and peak-memory accounting.

  * Read-only cartridge tier abstraction: RamTier (hot RAM) and MmapTier (ColdTier,
    a memory-mapped file of float32 rows) — same `lookup(idx)` contract, swap by one line.
  * SENSE 5-trit packing (base-3, 5 trits/byte — the Kerna `lut_mm` format, R31):
    round-trip exact; compact cartridge storage.
  * Peak accounting discipline (R31 §1.3): judge a compact format by
    `stored + decode temporary buffer` PEAK, not by stored bytes alone.
    A naive "materialize the whole table to fp32" decode INVERTS the peak
    (peak > fp32 baseline) — the streaming path (row chunks) must have 0 inversions.
"""
from __future__ import annotations

import math
import os
import time
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------- 5-trit packing (base-3, 5 trits / byte)
_POW3 = (1, 3, 9, 27, 81)
N_BYTES_5 = 243   # 3^5


def pack_5trit(trits: np.ndarray) -> bytes:
    """trits: int array in {0,1,2}; packs 5 trits per byte (little-endian base-3)."""
    t = np.asarray(trits, dtype=np.int16).ravel()
    assert t.min() >= 0 and t.max() <= 2
    n = len(t)
    nb = (n + 4) // 5
    pad = nb * 5 - n
    if pad:
        t = np.concatenate([t, np.zeros(pad, dtype=np.int16)])
    g = t.reshape(nb, 5).astype(np.int32)
    val = (g * np.asarray(_POW3, dtype=np.int32)[None, :]).sum(axis=1)
    return bytes(val.astype(np.uint8).tolist())


def unpack_5trit(buf: bytes, n: int) -> np.ndarray:
    out = np.zeros(len(buf) * 5, dtype=np.int16)
    for i, b in enumerate(buf):
        v = int(b)
        for j in range(5):
            out[i * 5 + j] = v % 3
            v //= 3
    return out[:n]


# ---------------------------------------------------------------- per-row ternary (5-trit) & int4 quantizers
def ternary_quantize_rows(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-row symmetric ternary quantization. Returns (trits int8 {-1,0,1} [F,d], scales fp16 [F])."""
    X = np.asarray(X, dtype=np.float32)
    scale = np.max(np.abs(X), axis=1).astype(np.float16)
    s = np.maximum(scale.astype(np.float32), 1e-12)
    q = np.clip(np.round(X / s[:, None]), -1.0, 1.0).astype(np.int8)
    return q, scale


def ternary_dequantize_rows(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (q.astype(np.float32) * np.asarray(scale, dtype=np.float32)[:, None]).astype(np.float32)


def pack_rows_5trit(X: np.ndarray) -> Dict:
    """Pack a [F,d] matrix as per-row ternary, 5 trits/byte + fp16 row scales."""
    q, scale = ternary_quantize_rows(X)
    F, d = q.shape
    packed_bytes = F * ((d + 4) // 5)
    blob = b"".join(pack_5trit((q[i] + 1).astype(np.int16)) for i in range(F))
    return {"blob": blob, "scales": scale, "shape": (F, d), "stored_bytes": len(blob) + 2 * F}


def unpack_rows_5trit(blob: Dict) -> np.ndarray:
    F, d = blob["shape"]
    nb = (d + 4) // 5
    out = np.zeros((F, d), dtype=np.float32)
    b = blob["blob"]
    for i in range(F):
        tr = unpack_5trit(b[i * nb:(i + 1) * nb], d) - 1
        out[i] = tr.astype(np.float32) * float(blob["scales"][i])
    return out


def int4_quantize_rows(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-row symmetric int4 (-7..7) — the 'int4_stream' storage of R31."""
    X = np.asarray(X, dtype=np.float32)
    scale = (np.max(np.abs(X), axis=1) / 7.0).astype(np.float16)
    s = np.maximum(scale.astype(np.float32), 1e-12)
    q = np.clip(np.round(X / s[:, None]), -7, 7).astype(np.int8)
    return q, scale


def int4_dequantize_rows(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (q.astype(np.float32) * np.asarray(scale, dtype=np.float32)[:, None]).astype(np.float32)


# ---------------------------------------------------------------- tiers
class RamTier:
    """Hot tier: rows live in a RAM array.  lookup(idx) -> rows."""

    name = "ram"

    def __init__(self, rows: np.ndarray):
        self.rows = np.ascontiguousarray(rows, dtype=np.float32)

    def lookup(self, idx: np.ndarray) -> np.ndarray:
        return self.rows[idx]

    def stored_bytes(self) -> int:
        return int(self.rows.nbytes)


class MmapTier:
    """Cold tier (ColdTier from R33): float32 rows in a memory-mapped file."""

    name = "mmap"

    def __init__(self, path: str, shape: Tuple[int, int]):
        self.path = path
        self.shape = tuple(shape)
        self.mm = np.memmap(path, dtype=np.float32, mode="r", shape=self.shape)

    def lookup(self, idx: np.ndarray) -> np.ndarray:
        return np.asarray(self.mm[idx])

    def stored_bytes(self) -> int:
        return int(math.prod(self.shape) * 4)


def write_mmap_tier(path: str, rows: np.ndarray) -> MmapTier:
    rows = np.ascontiguousarray(rows, dtype=np.float32)
    with open(path, "wb") as f:
        f.write(rows.tobytes())
    return MmapTier(path, rows.shape)


def bench_lookup(tier, n: int = 20000, seed: int = 0, batch: int = 1) -> float:
    """Mean µs per lookup (or per batch of `batch` lookups).  Pure Python loop, same as R33."""
    rng = np.random.default_rng(seed)
    F = tier.rows.shape[0] if hasattr(tier, "rows") else tier.shape[0]
    idxs = rng.integers(0, F, size=(n, batch))
    # warm
    for j in range(min(50, n)):
        tier.lookup(idxs[j])
    t0 = time.perf_counter()
    for j in range(n):
        tier.lookup(idxs[j])
    dt = (time.perf_counter() - t0) / n * 1e6
    return float(dt)


# ---------------------------------------------------------------- peak-memory accounting (R31 discipline)
def memory_accounting(F: int, d: int, chunks: Iterable[int] = (1, 8, 32, 256)) -> Dict:
    """Compare compact cartridge storage schemes by `stored + decode buffer` PEAK.

    Baseline = fp32 table in RAM (stored F*d*4, no decode buffer).
    A scheme is 'inversion trapped' if its peak EXCEEDS the fp32 baseline peak.
    """
    baseline = F * d * 4
    row_f32 = d * 4
    schemes = {
        "fp16": {"stored": F * d * 2, "needs_decode": False, "row_scratch": 0},
        "int4_stream": {"stored": F * d // 2 + 2 * F, "needs_decode": True, "row_scratch": row_f32},
        "trit5_stream": {"stored": F * ((d + 4) // 5) + 2 * F, "needs_decode": True, "row_scratch": row_f32},
    }
    out = {"F": F, "d": d, "baseline_fp32_bytes": baseline, "schemes": {}}
    for name, s in schemes.items():
        row = {"stored_bytes": int(s["stored"]), "compression_vs_fp32": round(baseline / max(1, s["stored"]), 3)}
        peaks = {}
        for c in chunks:
            c = min(int(c), F)
            buf = c * s["row_scratch"] if s["needs_decode"] else 0
            peak = s["stored"] + buf
            peaks[str(c)] = {"decode_buffer_bytes": int(buf), "peak_bytes": int(peak),
                             "peak_over_baseline": round(peak / baseline, 4),
                             "inversion": bool(peak > baseline)}
        row["streaming_peaks"] = peaks
        # naive control: materialize the WHOLE table to fp32 before decoding
        if s["needs_decode"]:
            naive_peak = s["stored"] + baseline
            row["naive_materialize_peak_bytes"] = int(naive_peak)
            row["naive_inversion"] = bool(naive_peak > baseline)
        else:
            row["naive_materialize_peak_bytes"] = int(s["stored"])
            row["naive_inversion"] = bool(s["stored"] > baseline)
        row["streaming_inversions"] = int(sum(1 for p in peaks.values() if p["inversion"]))
        out["schemes"][name] = row
    out["total_streaming_inversions"] = int(sum(s["streaming_inversions"] for s in out["schemes"].values()))
    out["naive_inversion_count"] = int(sum(1 for s in out["schemes"].values() if s["naive_inversion"]))
    return out


def streaming_decode(tier_or_rows, chunk: int = 8) -> np.ndarray:
    """Decode a compact cartridge in row chunks, keeping a bounded scratch buffer."""
    # placeholder used only for accounting tests; the real decode path is below
    raise NotImplementedError


def decode_trit5_streaming(blob: Dict, chunk: int = 8) -> np.ndarray:
    """Streaming 5-trit decode: unpack `chunk` rows at a time into one reused scratch buffer."""
    F, d = blob["shape"]
    nb = (d + 4) // 5
    out = np.zeros((F, d), dtype=np.float32)
    scratch = np.zeros((chunk, d), dtype=np.float32)        # bounded decode buffer
    b = blob["blob"]
    for i0 in range(0, F, chunk):
        i1 = min(F, i0 + chunk)
        for j, i in enumerate(range(i0, i1)):
            tr = unpack_5trit(b[i * nb:(i + 1) * nb], d) - 1
            scratch[j] = tr.astype(np.float32) * float(blob["scales"][i])
        out[i0:i1] = scratch[: i1 - i0]
    return out


def decode_int4_streaming(q: np.ndarray, scale: np.ndarray, chunk: int = 8) -> np.ndarray:
    F, d = q.shape
    out = np.zeros((F, d), dtype=np.float32)
    scratch = np.zeros((chunk, d), dtype=np.float32)
    for i0 in range(0, F, chunk):
        i1 = min(F, i0 + chunk)
        scratch[: i1 - i0] = q[i0:i1].astype(np.float32) * np.asarray(scale)[i0:i1, None].astype(np.float32)
        out[i0:i1] = scratch[: i1 - i0]
    return out
