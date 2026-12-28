#!/usr/bin/env bash
# One-command Kerna validation/benchmark run for Kaggle GPU (T4 x2) notebooks.
# Usage in a Kaggle code cell:  !bash kerna/benchmarks/kaggle_run.sh
# or download this file and run: !bash kaggle_run.sh
set -euo pipefail

REPO="${KERNA_REPO:-https://github.com/ahnkicheon/kerna.git}"
DIR="${KERNA_DIR:-/kaggle/working/kerna}"
OUT="${KERNA_OUT:-/kaggle/working/kerna_kaggle_out}"
mkdir -p "$OUT"

echo "== environment =="
uname -a || true
nvidia-smi || echo "nvidia-smi not found (CPU/TPU environment)"
python3 - <<'PY'
try:
    import torch
    print("torch", torch.__version__, "cuda_available", torch.cuda.is_available(),
          "device_count", torch.cuda.device_count())
    if torch.cuda.is_available():
        print("device0", torch.cuda.get_device_name(0))
except Exception as e:
    print("torch check failed:", e)
PY

if [ ! -d "$DIR/.git" ]; then
  git clone "$REPO" "$DIR"
else
  (cd "$DIR" && git pull --ff-only) || true
fi
cd "$DIR"

echo "== Kerna compiler/test suite on this VM's CPU =="
export TORCH_PYTHON="${TORCH_PYTHON:-python3}"
python3 tests/run_tests.py --threads "${KERNA_THREADS:-4}" --json-out "$OUT/tests.json"

echo "== v0.2.0 closed-loop harness (A0..A4 ablations, CPU seconds) =="
python3 harness/closed_loop.py --threads "${KERNA_THREADS:-4}" --seeds "${KERNA_HARNESS_SEEDS:-5}" \
  --steps "${KERNA_HARNESS_STEPS:-150}" \
  --runs-dir "$OUT/harness_runs" --ledger "$OUT/harness_ledger.jsonl" --ledger-md "$OUT/harness_ledger.md"

echo "== Kerna vs PyTorch CPU benchmark =="
python3 benchmarks/run_benchmarks.py --torch-python "$TORCH_PYTHON" \
  --threads "${KERNA_THREADS:-4}" --trials "${KERNA_TRIALS:-3}" \
  --json-out "$OUT/cpu_benchmarks.json"

echo "== emit CUDA kernels and run GPU self-test =="
./kernac build examples/transformer_block.krn --backend cuda -o "$OUT/kerna_transformer.cu"
NVCC="$(command -v nvcc || true)"
if [ -z "$NVCC" ] && [ -x /usr/local/cuda/bin/nvcc ]; then
  NVCC=/usr/local/cuda/bin/nvcc
fi
if [ -n "$NVCC" ]; then
  "$NVCC" -O2 -arch=native "$OUT/kerna_transformer.cu" -o "$OUT/kerna_cuda_selftest"
  "$OUT/kerna_cuda_selftest" | tee "$OUT/cuda_selftest.txt"
else
  echo "nvcc not available in this runtime; CUDA source kept at $OUT/kerna_transformer.cu"
fi

echo "== done: artifacts in $OUT =="
ls -lh "$OUT"
