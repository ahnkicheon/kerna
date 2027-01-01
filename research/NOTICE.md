# Kerna Research — License, AI Disclosure & Weights Policy

Copyright 2026 ahnkicheon / Hyeonjun Bae.

## License — AGPL-3.0-only + No Anthropic

Everything in this `research/` directory (architecture blueprints, experiment reports,
reference code and result JSONs) is part of Kerna and is licensed under the
**GNU Affero General Public License, version 3 only (AGPL-3.0-only)**, together with the
additional **“No Anthropic”** restriction stated in the repository root:
see [`../LICENSE`](../LICENSE) and [`../NOTICE.md`](../NOTICE.md).
As with the rest of Kerna, treat this as **source-available**, not strict OSI open source.

## AI-generated — feedback very welcome

All research reports, blueprints and code in this directory were produced by **AI**
(LLM-driven research agents, `₩0`, local CPU only, synthetic toy worlds, no network).
They are **AI-generated research / code**. Feedback, critique, independent reproductions
and PRs are warmly welcomed.

## Weights policy — models stay PRIVATE

Kerna is an integrated stack: a C11 AI language/runtime + open architecture blueprints +
verified experiment reports (including rejected hypotheses and self-doubt audits).
Because our models are built via **distillation and continual learning**, trained or
distilled **model weights** — checkpoints and cartridges such as `*.pt`, `*.pth`,
`*.bin`, `*.safetensors`, `*.gguf` — are **NOT published** and stay private to keep the
project's positioning clear. No weights are stored in this repository; the reports
state where a locally trained checkpoint was used and report its measured numbers.
