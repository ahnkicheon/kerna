"""R38 common utilities — local CPU only (1 thread/process), ₩0, no network."""
from __future__ import annotations

import json
import os
import random
import sys
import time

import numpy as np
import torch

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(ROOT, "results")
RUNS_DIR = os.path.join(RESULTS_DIR, "runs")
SEEDS = (0, 1, 2)


def set_threads(n: int = 1) -> None:
    torch.set_num_threads(int(n))


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().tolist()
    raise TypeError(f"not serializable: {type(o)}")


def read_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def cpu_now() -> float:
    return float(time.process_time())


def mean_std(xs):
    xs = list(xs)
    if not xs:
        return None, None
    if len(xs) == 1:
        return float(xs[0]), 0.0
    a = np.asarray(xs, dtype=np.float64)
    return float(a.mean()), float(a.std(ddof=0))


def sha_short(s: str) -> str:
    import hashlib
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:12]
