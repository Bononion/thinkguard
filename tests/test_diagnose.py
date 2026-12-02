"""thinkguard.diagnose on the tiny model (conftest.py, 2 layers), on CPU in float32."""

import json

import pytest

torch = pytest.importorskip("torch")

from test_agreement import EXAMPLES  # noqa: E402

from thinkguard import diagnose  # noqa: E402
from thinkguard.evaluation.agreement import agreement, drafting, output_matches  # noqa: E402
from thinkguard.evaluation.generate import generate_batch  # noqa: E402
from thinkguard.prompts import encode  # noqa: E402


def test_diagnose_gathers_agreement_and_drafting_per_exit(model):
    prompts = [encode(e, "infer").input_ids for e in EXAMPLES]
    outputs = [r["generated_ids"] for r in generate_batch(model, prompts, "explanation", max_new_tokens=8)]
    result = diagnose.diagnose(model, EXAMPLES, outputs, [1, 2], [2, 4])
    matches = output_matches(model, prompts, outputs, [1])[1]
    assert result[1]["agreement"] == agreement(model, EXAMPLES, [1])[1]
    assert result[1]["drafting"][4] == [sum(c) for c in zip(*(drafting(m, 4) for m in matches), strict=True)]
    assert result[2]["drafting"][2][0] + result[2]["drafting"][2][2] == sum(map(len, outputs))  # every token once


def test_diagnose_runs_batch_size_rows_per_forward_with_the_same_result(model, monkeypatch):
    """An L4 runs out of memory at 8 rows per forward (#71): batch_size lowers it and changes nothing in float32."""
    prompts = [encode(e, "infer").input_ids for e in EXAMPLES]
    outputs = [r["generated_ids"] for r in generate_batch(model, prompts, "explanation", max_new_tokens=8)]
    whole = diagnose.diagnose(model, EXAMPLES, outputs, [1], [2])
    rows, forward = [], model.forward
    monkeypatch.setattr(model, "forward", lambda *a, **k: rows.append(len(k["input_ids"])) or forward(*a, **k))
    assert diagnose.diagnose(model, EXAMPLES, outputs, [1], [2], batch_size=1) == whole
    assert rows == [1] * 4  # 2 examples, one at a time, in agreement and in output_matches


def test_diagnose_refuses_predictions_of_another_split(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnose, "load_split", lambda name: EXAMPLES)
    path = tmp_path / "p.jsonl"
    path.write_text(json.dumps({"example_id": "test:0", "generated_ids": [1]}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not the validation split's"):
        diagnose.main(["--condition", "C", "--predictions", str(path), "--exits", "8"])
