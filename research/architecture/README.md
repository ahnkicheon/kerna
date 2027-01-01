# Kerna research — architecture blueprints

> **License:** GNU AGPL-3.0-only + “No Anthropic” restriction (see [`../../LICENSE`](../../LICENSE) and
> [`../../NOTICE.md`](../../NOTICE.md)). **AI-generated** research — feedback very welcome.
> **Weights are private:** no checkpoints, cartridges or other trained weights live in this repository
> (see [`../NOTICE.md`](../NOTICE.md)).

| File | What it is |
|---|---|
| [`BLUEPRINT_5T_1T_EQUIV.md`](BLUEPRINT_5T_1T_EQUIV.md) | `Kerna-5T` blueprint (Korean): a 5T-parameter model that runs at ≤1T-class active compute — storage/bandwidth first principles (`Kerna lut_mm` 5-trit at 1.6016 b/w = 1.00 TB for 5T), the four pillars (ultra-sparse MoE, Engram static memory, hybrid GDN-2 + few attention heads with KVBits, ternary PTQ/QAT + DAMP recurrent state), and the path that distils post-training deltas (`ΔW`) as well as pretraining knowledge. |

These are design documents, not claims of measured capability at 5T scale; each pillar links to the
round (`R16`–`R30`) that measured it at toy scale. Reports for `R29`–`R38` are in [`../reports/`](../reports/).
