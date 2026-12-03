"""thinkguard.benchmark on the tiny model (conftest.py, 2 layers, float32, CPU)."""

import dataclasses
import json
from itertools import product

import pytest
import yaml
from test_prompts import example

torch = pytest.importorskip("torch")

from thinkguard import benchmark  # noqa: E402
from thinkguard.benchmark import BenchmarkConfig, run  # noqa: E402
from thinkguard.config import load  # noqa: E402
from thinkguard.paths import ROOT  # noqa: E402

EXAMPLES = [dataclasses.replace(example(), example_id=f"e{i}", user_prompt=u)
            for i, u in enumerate(["Where?", "Is this ok?", "Hi"])]  # fmt: skip
CONFIG = BenchmarkConfig(condition="C", split="smoke", mode="explanation", max_new_tokens=6, exit=1,
                         draft_tokens=[None, 2], repeats=2, warmup=1, seed=0)  # fmt: skip


def test_run_times_every_row_with_every_decoder_once_per_repeat_in_a_shuffled_order(model, tmp_path):
    run(model, EXAMPLES, CONFIG, tmp_path / "timing.jsonl")
    rows = [json.loads(x) for x in (tmp_path / "timing.jsonl").read_text(encoding="utf-8").splitlines()]
    jobs = [(r["repeat"], r["example_id"], r["draft_tokens"]) for r in rows]
    plain = list(product(range(2), ["e0", "e1", "e2"], [None, 2]))
    assert [j[0] for j in jobs] == [0] * 6 + [1] * 6  # each repeat is one block, warm-up not written
    assert sorted(jobs, key=str) == sorted(plain, key=str) and jobs[:6] != plain[:6]
    ar = {r["example_id"]: r for r in rows if r["draft_tokens"] is None}
    for r in rows:
        assert 0 < r["model_ms"] <= r["e2e_ms"]
        assert r["tokens"] == ar[r["example_id"]]["tokens"]  # E-SSD's tokens are greedy's in float32
        assert r["allocated"] is r["peak_allocated"] is r["peak_reserved"] is None  # no CUDA
        assert r["attention"] == "sdpa"  # transformers' default; nothing in load() changes it
        if r["draft_tokens"] is None:
            assert (r["forwards_full"], r["forwards_draft"]) == (r["tokens"], 0)  # one forward per token
        else:
            assert r["forwards_draft"] > 0


@pytest.mark.parametrize(
    "field, value",
    [("mode", "verbose"), ("repeats", 0), ("warmup", -1), ("draft_tokens", []), ("draft_tokens", [2, 2]),
     ("draft_tokens", [None, 0]), ("exit", None)],
)  # fmt: skip
def test_config_rejects_bad_values(field, value):
    with pytest.raises(ValueError):
        dataclasses.replace(CONFIG, **{field: value})


def test_main_stops_on_a_busy_gpu_before_reading_the_split(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(dataclasses.asdict(CONFIG)), encoding="utf-8")
    monkeypatch.setattr(benchmark, "gpu_memory_used", lambda: [2000])
    monkeypatch.setattr(benchmark, "load_split", lambda name: pytest.fail("read the split on a busy GPU"))
    with pytest.raises(ValueError, match="another process"):
        benchmark.main(["--config", str(path)])


@pytest.mark.parametrize("path", sorted((ROOT / "configs/decode").glob("*.yaml")), ids=lambda p: p.name)
def test_every_committed_benchmark_config_loads(path):
    load(path, BenchmarkConfig)
