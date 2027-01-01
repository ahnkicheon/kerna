# Kerna-Core v0 — R38 unified architecture (reference code)

> **License:** GNU AGPL-3.0-only + “No Anthropic” restriction (see [`../../LICENSE`](../../LICENSE) and
> [`../../NOTICE.md`](../../NOTICE.md)). **AI-generated code** — feedback very welcome.
> **Weights are private:** no checkpoints, cartridges or other trained weights live in this repository
> (see [`../NOTICE.md`](../NOTICE.md)).

Isolated lab · ₩0 · local CPU (1 thread/process) · no network · no external repo edits · no public weights · no PII.

## What this is

One runnable architecture `KernaCoreV0` (`kernacore.py`) integrating:

| component | source | where |
|---|---|---|
| K-I Split: fixed orthonormal value space `E_val` + read-only K-Cartridge (keys `K_cart`, per-table values `V_cart`) | R29/R32/R33 | `world38.py`, `kernacore.py`, `cartridge.py` |
| `reinject_sandwich` deep loop (pre/post RMSNorm + `x0` re-injection, no Parcae gate) + straight-through symbolic latch | R35 (+ R38 latch) | `kernacore.py` |
| CFDN / GDN2 / Attn sequence mixer slot | R33 / Kerna v1.34.0 | `mixers.py` |
| Nullify-ActSteer post-hoc context-conditional steering hook | R34 | `kernacore.py::NullifySteerHook` |
| SENSE 5-trit packing / int4_stream + `stored + decode buffer` peak accounting, RAM/mmap tier swap | R31/R33 | `cartridge.py`, `memory_r38.py` |
| Soft-MTP / DUME plug-points | R36/R37 readiness | `plugins.py` |

One toy world `World38` (`world38.py`) with two instantiations:
- `kind='chase'` (n=64): fresh random lookup table **every batch** (non-memorizable), rule ops = affine mod-64 (learned operator bank). Train **k=2 only**, evaluate depth **k=1..8** (mixed / rule-only / lookup-only slices).
- `kind='mod8'` (n=8): exact-token-collision world (VAL7 = bias token = valid answer, R34's rules) for the Nullify-ActSteer hook.

## Run

```bash
python3 tests/test_core.py          # 17/17 PASS (~4 CPU-s)
python3 run_all.py chase --arms full,no_sandwich,no_cartridge,cfdn,gdn2,no_latch --seeds 0,1,2
python3 run_all.py collision --seeds 0,1,2
python3 run_all.py memory           # needs a locally trained checkpoint in results/runs/ckpt/ (not published)
python3 run_all.py summary          # -> results/r38_summary_2027-01-01.json (from results/runs/*.json)
```

Full report: [`../reports/R38_Kerna_Core_v0_2027-01-01.md`](../reports/R38_Kerna_Core_v0_2027-01-01.md) ·
summary `results/r38_summary_2027-01-01.json` · memory `results/r38_memory_2027-01-01.json` ·
tests `results/test_results_2027-01-01.json` · per-seed raw JSONs `results/runs/*.json`.

Trained checkpoints (`results/runs/ckpt/*.pt`) are **not** included and are git-ignored — see
[`../NOTICE.md`](../NOTICE.md).
