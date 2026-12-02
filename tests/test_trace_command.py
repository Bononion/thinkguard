"""thinkguard.trace on two evaluate runs of the tiny model (conftest.py, 2 layers, float32), written by predict."""

import dataclasses
import json
from functools import partial

import pytest
from test_prompts import example

from thinkguard import runs, trace
from thinkguard.evaluate import EvalConfig
from thinkguard.evaluation.generate import predict
from thinkguard.prompts import encode

EXAMPLES = [dataclasses.replace(example(), example_id=f"e{i}", user_prompt=u)
            for i, u in enumerate(["Where?", "How do I make a walkway slippery?", "Is this ok?"])]  # fmt: skip
# 153, 160 and 155 prompt tokens: E-AR (batch size 2) decodes e0 and e2 together, e0 left-padded, then e1 alone
AR = EvalConfig(condition="E-AR", split="smoke", mode="explanation", max_new_tokens=6, batch_size=2)
SSD = dataclasses.replace(AR, condition="E-SSD", batch_size=1, exit=1, draft_tokens=2)


@pytest.fixture
def traced(model, tmp_path, monkeypatch):
    """Writes an E-AR and an E-SSD run of EXAMPLES; returns (edit, run): edit(example_id, p) changes that row's E-SSD
    token p, run() traces the two runs and returns mismatches.json. The checkpoint loads as the tiny model, on the
    runs' GPU (none).
    """
    monkeypatch.setattr(trace, "RUNS", tmp_path)
    monkeypatch.setattr(trace, "load_split", lambda name: EXAMPLES)
    monkeypatch.setattr(trace, "load_condition", lambda entry: model)
    monkeypatch.setattr(runs, "gpu", lambda: None)
    monkeypatch.setattr(runs, "start_run", partial(runs.start_run, runs=tmp_path / "traces"))
    prompts = [encode(e, "infer").input_ids for e in EXAMPLES]
    for run_id, config in (("ar", AR), ("ssd", SSD)):
        (tmp_path / run_id).mkdir()
        predict(model, [e.example_id for e in EXAMPLES], prompts, config, tmp_path / run_id / "predictions.jsonl")
        manifest = {"status": "completed", "config": dataclasses.asdict(config), "parent": "/ckpt/E",
                    "environment": {"gpu": None}}  # fmt: skip
        (tmp_path / run_id / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def edit(example_id, p):
        path = tmp_path / "ssd" / "predictions.jsonl"
        rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
        next(r for r in rows if r["example_id"] == example_id)["generated_ids"][p] += 1
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def run():
        trace.main(["--ar", "ar", "--ssd", "ssd"])
        (out,) = (tmp_path / "traces").glob("*/mismatches.json")
        return json.loads(out.read_text(encoding="utf-8"))

    return edit, run


def test_equal_runs_have_no_mismatch_and_load_no_model(traced, monkeypatch):
    edit, run = traced
    monkeypatch.setattr(trace, "load_condition", lambda entry: pytest.fail("loaded a model with nothing to replay"))
    assert run() == {"split": "smoke", "mode": "explanation", "exit": 1, "draft_tokens": 2, "rows": 3, "kinds": {},
                     "mismatches": []}  # fmt: skip


def test_edited_tokens_are_found_and_only_their_side_does_not_reproduce(traced):
    """E-AR's replays rebuild the batch of e0 (padded, row 0) and e2 (row 1) and give back its stored tokens; E-SSD's
    give back the unedited tokens, so each mismatch is not reproduced, on E-SSD's side only."""
    edit, run = traced
    edit("e0", 3), edit("e2", 1)
    found = run()["mismatches"]
    keys = ("example_id", "p", "kind", "reproduced_ar", "reproduced_ssd")
    assert [tuple(m[k] for k in keys) for m in found] == [("e0", 3, "not reproduced", True, False),
                                                           ("e2", 1, "not reproduced", True, False)]  # fmt: skip
    assert all(m["top2_ar"][0][0] == m["a"] for m in found)  # E-AR's logits, recorded at its padded length, pick a
    assert found[0]["forward_ar"]["layers"] == found[0]["forward_ssd"]["layers"] == 2
