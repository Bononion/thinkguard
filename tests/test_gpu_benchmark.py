"""thinkguard.benchmark's noise band (protocol.md, Selection rules, Extension: Timing) with the real C on the smoke
split, bf16 on CUDA: two back-to-back runs of one config give each decoder medians within 3% of the first run's.

Run alone on the GPU host after building data/interim/ (README, Evaluate), on the GPU type the timing runs use (#84,
#89): uv run pytest tests/test_gpu_benchmark.py -m gpu -s, which prints the medians. Other gpu test files would load
models into the same process and change the memory numbers.
"""

import json
from statistics import median

import pytest
import torch

from thinkguard import registry
from thinkguard.benchmark import BenchmarkConfig, run
from thinkguard.data.manifest import load_split
from thinkguard.models import load_condition

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")]
BAND = 0.03  # protocol.md, Timing: noise band
CONFIG = BenchmarkConfig(condition="C", split="smoke", mode="decision", max_new_tokens=128, exit=16,
                         draft_tokens=[None, 2], repeats=2, warmup=2, seed=0)  # fmt: skip


def test_two_back_to_back_runs_agree_within_the_noise_band(tmp_path):
    model, examples, medians = load_condition(registry.load()["C"]), load_split(CONFIG.split), []
    for i in range(2):
        run(model, examples, CONFIG, tmp_path / f"{i}.jsonl")
        rows = [json.loads(x) for x in (tmp_path / f"{i}.jsonl").read_text(encoding="utf-8").splitlines()]
        assert all(r["peak_reserved"] >= r["peak_allocated"] >= r["allocated"] > 0 for r in rows)
        medians.append({f"{k} {key}": median(r[key] for r in rows if r["draft_tokens"] == k)
                        for k in CONFIG.draft_tokens for key in ("model_ms", "e2e_ms")})  # fmt: skip
    print(medians)
    first, second = medians
    assert all(abs(second[x] - first[x]) <= BAND * first[x] for x in first), medians
