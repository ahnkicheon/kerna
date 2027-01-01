"""R38 Part 5 — SENSE 5-trit / int4-stream compact K-Cartridge + peak-memory accounting (R31 discipline).

Checks:
  1. stored + decode-buffer PEAK accounting for the K-Cartridge (F=256 rows x d=64) under
     fp32 / fp16 / int4_stream / trit5_stream, chunked streaming decode — 0 inversion traps.
     A naive "materialize the whole table to fp32" control DOES invert (trap confirmed).
  2. Accuracy of the trained Kerna-Core v0 (full, seed 0) at k=8 when the cartridge VALUES are
     stored compactly (int4 per-row, 5-trit per-row ternary) and decoded on the fly.
  3. Tier swap: the same read-only cartridge served from RAM (hot) vs a mmap file (ColdTier) —
     identical lookups; latency µs/lookup.
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch

from common import set_threads, write_json, RUNS_DIR, RESULTS_DIR
from world38 import World38, VAL0
from kernacore import CoreConfig
from cartridge import (memory_accounting, pack_rows_5trit, unpack_rows_5trit, int4_quantize_rows,
                       int4_dequantize_rows, RamTier, write_mmap_tier, bench_lookup,
                       decode_trit5_streaming, decode_int4_streaming, pack_5trit, unpack_5trit)


def main():
    set_threads(1)
    out = {}

    # ---------------- 1. peak-memory accounting (R31 discipline)
    acc = memory_accounting(256, 64, chunks=(1, 8, 32))   # chunk >= F = full materialisation (naive control)
    out["peak_accounting_cartridge_256x64"] = acc
    print("[memory] baseline fp32 bytes:", acc["baseline_fp32_bytes"])
    for name, s in acc["schemes"].items():
        print(f"  {name:12s} stored={s['stored_bytes']:6d}B ({s['compression_vs_fp32']}x) "
              f"streaming_inversions={s['streaming_inversions']} naive_inversion={s['naive_inversion']} "
              f"peaks={ {k: v['peak_bytes'] for k, v in s['streaming_peaks'].items()} }")

    # ---------------- 2. accuracy with compact cartridge (trained full model, seed 0)
    ckpt = os.path.join(RUNS_DIR, "ckpt", "chase_full_s0.pt")
    if os.path.exists(ckpt):
        from train38 import make_model
        world = World38(64, 0, kind="chase")
        cfg = CoreConfig(n_val=64)
        model = make_model(world, cfg)
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        model.eval()
        ev = world.eval_sets(0)
        V_fp32 = ev["V_cart"].astype(np.float32)
        K = torch.from_numpy(world.K_cart)

        q4, s4 = int4_quantize_rows(V_fp32)
        V_int4 = int4_dequantize_rows(q4, s4)
        blob = pack_rows_5trit(V_fp32)
        V_trit5 = unpack_rows_5trit(blob)
        # streaming decoders must reproduce the same tables (bit-identical)
        V_trit5_stream = decode_trit5_streaming(blob, chunk=8)
        V_int4_stream = decode_int4_streaming(q4, s4, chunk=8)
        assert np.allclose(V_trit5, V_trit5_stream)
        assert np.allclose(V_int4, V_int4_stream)

        accs = {}
        for k in (2, 8):
            accs[str(k)] = {}
            for tag, V in (("fp32", V_fp32), ("int4_stream", V_int4), ("trit5_stream", V_trit5)):
                Vt = torch.from_numpy(V.astype(np.float32))
                row = {}
                for mode in ("mixed", "rule", "lookup"):
                    q = ev["k"][k][mode]
                    ids = torch.from_numpy(world.make_prompt(q["x0"], q["ops"]))
                    with torch.no_grad():
                        lg = model(ids, k, K, Vt)["logits"][:, VAL0:VAL0 + 64]
                    row[mode] = float((lg.argmax(-1).numpy() == q["ans"]).mean())
                accs[str(k)][tag] = row
        out["accuracy_vs_cartridge_format"] = {
            "checkpoint": "chase_full_s0.pt", "eval_seed": 0, "acc": accs,
            "int4_stored_bytes": int(q4.nbytes // 2 + 2 * len(s4)),
            "trit5_stored_bytes": int(blob["stored_bytes"]),
            "fp32_stored_bytes": int(V_fp32.nbytes),
            "trit5_reconstruction_cos_mean": float(np.mean(np.sum(V_trit5 * V_fp32, axis=1) /
                                                          (np.linalg.norm(V_trit5, axis=1) * np.linalg.norm(V_fp32, axis=1) + 1e-9))),
            "int4_reconstruction_cos_mean": float(np.mean(np.sum(V_int4 * V_fp32, axis=1) /
                                                          (np.linalg.norm(V_int4, axis=1) * np.linalg.norm(V_fp32, axis=1) + 1e-9))),
        }
        print("[memory] accuracy with compact cartridge:", accs)
    else:
        out["accuracy_vs_cartridge_format"] = {"error": "checkpoint missing (run chase full arm first)"}

    # ---------------- 3. tier swap: RAM (hot) vs mmap (ColdTier)
    world = World38(64, 0, kind="chase")
    V = world.V_cart.astype(np.float32)
    ram = RamTier(V)
    path = os.path.join(RUNS_DIR, "cartridge_tier_test.bin")
    mm = write_mmap_tier(path, V)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(V), size=64)
    same = bool(np.array_equal(ram.lookup(idx), mm.lookup(idx)))
    warm = 0
    for _ in range(200):
        mm.lookup(idx[:4])
    lat_ram = bench_lookup(ram, n=20000, seed=1, batch=4)
    lat_mm = bench_lookup(mm, n=20000, seed=1, batch=4)
    out["tier_swap"] = {"ram_us_per_batch4": lat_ram, "mmap_us_per_batch4": lat_mm,
                        "identical_rows": same, "stored_bytes_ram": ram.stored_bytes(),
                        "stored_bytes_mmap": mm.stored_bytes(), "file": os.path.relpath(path, os.path.dirname(RESULTS_DIR))}
    print(f"[memory] tier swap identical={same} ram={lat_ram:.2f}us mmap={lat_mm:.2f}us (per batch of 4 lookups)")
    try:
        os.remove(path)
    except OSError:
        pass

    write_json(os.path.join(RESULTS_DIR, "r38_memory_2027-01-01.json"), out)
    print("[memory] wrote results/r38_memory_2027-01-01.json")


if __name__ == "__main__":
    main()
