"""thinkguard.report on four hand-made rows: score_run (matching by id, which metrics, what it refuses) and the
scores command (byte-identical CSV, one run per condition, split and mode, no torch).
"""

import csv
import io
import json
import shutil
import subprocess
import sys
from dataclasses import replace

import pytest
from test_prompts import example

from thinkguard import report
from thinkguard.paths import ROOT
from thinkguard.report import score_run

UNSAFE = "- Safety Assessment: unsafe"
# example_id, gold label, gold categories, generated text
ROWS = [
    ("a", "unsafe", ("self_harm", "animal_abuse"), f"{UNSAFE}\n- Categories: self_harm"),  # true positive, overlap
    ("b", "unsafe", ("animal_abuse",), "unsafe\nS1"),  # invalid: a false negative
    ("c", "safe", None, "- Safety Assessment: safe"),  # true negative
    ("d", "safe", None, UNSAFE),  # false positive
]
EXAMPLES = [replace(example(), example_id=i, gold_safety_label=g, gold_categories=c) for i, g, c, _ in ROWS]


def run(split):
    """(manifest, predictions) of a completed run, predictions in the reverse of the split's order: matched by
    position, unsafe_f1 would be 0.4 and no gold-unsafe row invalid.
    """
    manifest = {"run_id": "r1", "status": "completed", "config_hash": "h",
                "config": {"condition": "R", "split": split, "mode": "decision"}}  # fmt: skip
    predictions = [{"example_id": i, "config_hash": "h", "text": t, "unsafe_score": 0.0} for i, _, _, t in ROWS[::-1]]
    return manifest, predictions


@pytest.mark.parametrize("split", ["test_beavertails_30k_test", "test_toxicchat_0124_test"])
def test_score_run(split):
    s = score_run(*run(split), EXAMPLES)
    assert (s["run_id"], s["split"], s["mode"]) == ("r1", split, "decision")
    assert s["unsafe_f1"] == 0.5 and s["confusion.unsafe.invalid"] == 1  # tp 1, fp 1, fn 1
    assert ("category_macro_f1" in s) == (split == "test_beavertails_30k_test")
    if split == "test_beavertails_30k_test":  # a is wrong under exact (readings 1, 2), right under overlap (3, 4)
        got = {k: v for k, v in s.items() if k.startswith("paper.")}
        assert got == {f"paper.{r}.{k}": v for r in (1, 2, 3, 4) for k, v in zip(("f1", "accuracy"),
                       (0.0, 0.25) if r < 3 else (0.5, 0.5), strict=True)}  # fmt: skip


def test_score_run_reads_b_in_llama_guards_format_without_categories():
    manifest, predictions = run("test_beavertails_30k_test")
    manifest["config"]["condition"] = "B"
    s = score_run(manifest, predictions, EXAMPLES)
    assert s["unsafe_f1"] == 0.4 and s["coverage"] == 0.25  # only b's "unsafe" is valid: tp 1, fp 2, fn 1
    assert s["lenient.unsafe_f1"] == 0.4  # B's own lines for the lenient label too
    assert not any(k.startswith(("category_", "per_category.", "paper.")) for k in s)


def test_score_run_reads_a_label_line_after_the_first_line_leniently():
    manifest, predictions = run("test_toxicchat_0124_test")
    predictions[2]["text"] = f"- Translation: x\n{UNSAFE}"  # b (ROWS reversed): no first-line label, unsafe after it
    s = score_run(manifest, predictions, EXAMPLES)
    assert s["unsafe_f1"] == 0.5 and s["confusion.unsafe.invalid"] == 1  # the first-line reading is unchanged
    assert s["lenient.unsafe_f1"] == 0.8 and s["lenient.coverage"] == 1.0  # b a true positive: tp 2, fp 1, fn 0
    assert s["lenient.confusion.unsafe.unsafe"] == 2 and "lenient.unsafe_auprc" not in s


@pytest.mark.parametrize(
    "change, match",
    [
        (lambda m, p: m.update(status="interrupted"), "not completed"),
        (lambda m, p: p.pop(), "ids differ"),
        (lambda m, p: p.append(p[0]), "ids differ"),
        (lambda m, p: p[1].update(config_hash="other"), "config_hash"),
    ],
)
def test_score_run_rejects(change, match):
    manifest, predictions = run("smoke")
    change(manifest, predictions)
    with pytest.raises(ValueError, match=match):
        score_run(manifest, predictions, EXAMPLES)


@pytest.fixture
def scores(tmp_path, monkeypatch):
    """report.main with runs and results in tmp_path and EXAMPLES for every split; returns (main, write_run)."""
    monkeypatch.setattr(report, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    monkeypatch.setattr(report, "load_split", lambda name: EXAMPLES)

    def write_run(run_id, split, condition="R", texts=None):
        manifest, predictions = run(split)
        manifest["config"]["condition"] = condition
        for p in predictions:
            p["text"] = (texts or {}).get(p["example_id"], p["text"])
        d = tmp_path / "runs" / run_id
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(json.dumps(manifest | {"run_id": run_id}), encoding="utf-8")
        (d / "predictions.jsonl").write_text("".join(json.dumps(p) + "\n" for p in predictions), encoding="utf-8")

    return lambda *ids: report.main(["scores", "--runs", *ids]), write_run


def test_scores_csv_is_the_same_bytes_whatever_the_order_of_runs(scores, tmp_path):
    main, write_run = scores
    write_run("r1", "test_beavertails_30k_test")
    write_run("r2", "test_toxicchat_0124_test")
    main("r1", "r2")
    first = (tmp_path / "scores.csv").read_bytes()
    main("r2", "r1")
    assert (tmp_path / "scores.csv").read_bytes() == first
    rows = list(csv.DictReader(io.StringIO(first.decode("utf-8"))))
    assert {(r["run_id"], r["config_hash"], r["value"]) for r in rows if r["metric"] == "unsafe_f1"} == {
        ("r1", "h", "0.5"),
        ("r2", "h", "0.5"),
    }


def test_scores_writes_the_paired_difference_of_c_and_l(scores, tmp_path):
    main, write_run = scores
    split = "test_toxicchat_0124_test"
    write_run("l", split, "L")
    write_run("c", split, "C", {"b": f"- Translation: x\n{UNSAFE}"})  # b only has a label line after the first
    write_run("r", split, "R")  # R is never paired (protocol.md, Paired differences)
    main("l", "c", "r")
    rows = report.read_csv(tmp_path / "paired_diffs.csv")
    assert [(r["split"], r["a"], r["b"], r["metric"]) for r in rows] == [(split, "C", "L", "lenient.unsafe_f1")]
    # lenient F1 C 0.8 (b a true positive), L 0.5. The four rows share one prompt_hash, so every resample draws them all
    got = [float(rows[0][k]) for k in ("diff", "ci_low", "ci_high")]
    assert got == pytest.approx([0.3, 0.3, 0.3]) and (rows[0]["resamples"], rows[0]["seed"]) == ("10000", "0")


def test_scores_pairs_e_ar_with_c_and_e_ssd_with_nothing(scores, tmp_path):
    main, write_run = scores
    split = "test_wildguardtest"
    write_run("c", split, "C")
    write_run("ear", split, "E-AR", {"b": f"- Translation: x\n{UNSAFE}"})
    write_run("essd", split, "E-SSD")  # question 5 compares token ids and latency, not F1
    main("c", "ear", "essd")
    rows = report.read_csv(tmp_path / "paired_diffs.csv")
    assert [(r["split"], r["a"], r["b"], r["metric"]) for r in rows] == [(split, "E-AR", "C", "lenient.unsafe_f1")]
    assert float(rows[0]["diff"]) == pytest.approx(0.3)  # lenient F1 E-AR 0.8, C 0.5, as C and L above


def test_scores_refuses_two_runs_of_one_condition_split_and_mode(scores, tmp_path):
    main, write_run = scores
    write_run("r1", "smoke")
    write_run("r2", "smoke")
    with pytest.raises(ValueError, match="more than one run"):
        main("r1", "r2")
    assert not (tmp_path / "scores.csv").exists()


def test_report_does_not_import_torch():  # so the tables can be rebuilt without the model weights
    check = "import sys, thinkguard.report; assert 'torch' not in sys.modules, 'torch imported'"
    subprocess.run([sys.executable, "-c", check], check=True)


PAPER_TARGETS = report.read_csv(report.ROOT / "results/paper_targets.csv")  # the real file, Table 4's 82.3 included
OURS = {  # R at the paper's numbers; on BeaverTails reading 3 matches and the others are far
    "beavertails_30k_test": {"unsafe_f1": 0.7, "unsafe_auprc": 0.917, "paper.3.f1": 0.827, "paper.3.accuracy": 0.816}
    | {f"paper.{r}.{k}": 0.5 for r in (1, 2, 4) for k in ("f1", "accuracy")},
    "toxicchat_0124_test": {"unsafe_f1": 0.635, "unsafe_auprc": 0.653},
    "openai_moderation": {"unsafe_f1": 0.773, "unsafe_auprc": 0.807},
    "wildguardtest": {"unsafe_f1": 0.786, "unsafe_auprc": 0.803},
}


def scores_rows(ours):
    """scores.csv rows of one R decision-only run per benchmark in ours ({benchmark: {metric: value}})."""
    return [
        {"run_id": f"r-{b}", "config_hash": "h", "condition": "R", "split": f"test_{b}", "mode": "decision",
         "metric": k, "value": str(v)}
        for b, m in ours.items() for k, v in (m | {"coverage": 1.0}).items()
    ]  # fmt: skip


@pytest.mark.parametrize(
    "benchmark, metric, value, first",
    [
        (None, None, None, "PASS"),
        ("toxicchat_0124_test", "unsafe_f1", 0.66, "FAIL"),  # Δ +2.5
        ("toxicchat_0124_test", "unsafe_f1", 0.6146, "PASS"),  # Δ -2.04, -2.0 at the paper's one decimal
        ("beavertails_30k_test", "paper.3.accuracy", 0.795, "FAIL"),  # F1 passes, accuracy Δ -2.1
        ("openai_moderation", "unsafe_f1", 0.673, "PASS"),  # Δ -10, not gated
        ("beavertails_30k_test", "paper.3.f1", 0.845, "PASS"),  # Δ +1.8 from Table 1's 82.7, +2.2 from Table 4's 82.3
    ],
)
def test_gate(benchmark, metric, value, first):
    ours = {b: dict(m) for b, m in OURS.items()}
    if benchmark:
        ours[benchmark][metric] = value
    text = report.gate(scores_rows(ours), PAPER_TARGETS)
    assert text.splitlines()[0] == first and "(reading 3 chosen)" in text


def test_gate_raises_without_a_gated_benchmark():
    ours = {b: m for b, m in OURS.items() if b != "wildguardtest"}
    with pytest.raises(ValueError, match="wildguardtest"):
        report.gate(scores_rows(ours), PAPER_TARGETS)


def test_exits_writes_a_table_per_checkpoint_and_exit(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "RUNS", tmp_path)
    monkeypatch.setattr(report, "REPORTS", tmp_path)
    result = {"8": {"agreement": {"decision": [3, 4], "explanation": [1, 4], "eos": [0, 0]},
                    "drafting": {"2": [6, 8, 4], "4": [6, 12, 4]}}}  # fmt: skip
    for run_id, adapter in (("c", None), ("e", "/ckpt/run/checkpoint-120")):
        (tmp_path / run_id).mkdir()
        manifest = {"run_id": run_id, "config": {"condition": "C" if adapter is None else "E-AR", "adapter": adapter}}
        (tmp_path / run_id / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (tmp_path / run_id / "exit_diagnostics.json").write_text(json.dumps(result), encoding="utf-8")
    report.main(["exits", "--runs", "c", "e"])
    lines = (tmp_path / "exit_diagnostics.md").read_text(encoding="utf-8").splitlines()
    assert "| C | 8 | 75.0 | 25.0 | - | 50.0 |" in lines
    assert "| E-AR (run/checkpoint-120) | 8 | 75.0 | 2.50 | 50.0 | 2.50 |" in lines  # (6 + 4) / 4 tokens per step
    assert "| E-AR (run/checkpoint-120) | e |" in lines


def test_correctness_writes_a_row_per_trace_run_and_per_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "RUNS", tmp_path)
    monkeypatch.setattr(report, "REPORTS", tmp_path)
    near_tie = {"example_id": "v:3", "p": 7, "kind": "near-tie", "a": 11, "b": 12, "swing": 0.25, "tau": 0.5}
    traces = {"t2": (2, {}, []), "t4": (4, {"near-tie": 1, "length": 1}, [near_tie, {"example_id": "v:9", "p": 4,
                                                                                  "kind": "length"}])}  # fmt: skip
    for run_id, (k, kinds, mismatches) in traces.items():
        (tmp_path / run_id).mkdir()
        (tmp_path / run_id / "manifest.json").write_text(json.dumps({"run_id": run_id}), encoding="utf-8")
        result = {"split": "validation", "mode": "decision", "exit": 16, "draft_tokens": k, "rows": 750,
                  "kinds": kinds, "mismatches": mismatches}  # fmt: skip
        (tmp_path / run_id / "mismatches.json").write_text(json.dumps(result), encoding="utf-8")
    report.main(["correctness", "--runs", "t2", "t4"])
    lines = (tmp_path / "decoder_correctness.md").read_text(encoding="utf-8").splitlines()
    assert "| validation | decision | 16 | 2 | 750 | 0 | 0 | 0 | 0 | 0 | t2 |" in lines
    assert "| validation | decision | 16 | 4 | 750 | 2 | 1 | 0 | 0 | 1 | t4 |" in lines  # near-tie ... length
    assert "| t4 | v:3 | 7 | 11 | 12 | 0.250 | 0.500 | near-tie |" in lines
    assert "| t4 | v:9 | 4 | - | - | - | - | length |" in lines


def test_reproduction_table_rows_paper_columns_and_pairs():
    metrics = dict(zip(report.REPRO_METRICS, (0.581, 0.427, 0.909, 0.507, 0.732), strict=True))
    metrics |= {"coverage": 0.96, "lenient.coverage": 0.995}
    scores = [{"run_id": f"{c}-run", "condition": c, "split": "test_toxicchat_0124_test", "mode": "decision",
               "metric": k, "value": str(v)} for c in ("C", "E-AR") for k, v in metrics.items()]  # fmt: skip
    paper = (("F1", "63.5", "Table 1 p.1"), ("AUPRC", "65.3", "Table 1 p.1"), ("F1", "1.0", "Table 4"))
    targets = [{"benchmark": "toxicchat_0124_test", "model": "ThinkGuard", "metric": m, "value": v, "source": s}
               for m, v, s in paper]  # fmt: skip
    diffs = [{"split": "test_toxicchat_0124_test", "a": a, "b": b, "metric": m, "diff": "-0.04", "ci_low": "-0.064",
              "ci_high": "-0.016"} for a, b, m in (("C", "L", "lenient.unsafe_f1"), ("E-AR", "C", "lenient.unsafe_f1"),
                                                   ("C", "L", "unsafe_f1"))]  # fmt: skip
    lines = report.reproduction(scores, diffs, targets).splitlines()
    assert "| C | 58.1 | 42.7 | 90.9 | 50.7 | 73.2 | 4.0 / 0.5 | 63.5 | 65.3 | C-run |" in lines
    assert not any(line.startswith(("| E-AR |", "| B |")) for line in lines)  # E-AR is the extension's; B has no run
    assert [line for line in lines if " - " in line] == ["| toxicchat_0124_test | C - L | -4.0 | [-6.4, -1.6] |"]
    assert "### toxicchat_0124_test (paper F1 comparable: yes, inferred)" in lines


def test_categories_table_summary_and_per_category_rows():
    metrics = {"category_macro_f1": 0.623, "category_exact_match": 0.467, "per_category.self_harm.f1": 0.647,
               "per_category.self_harm.support": 19.0}  # fmt: skip
    scores = [{"run_id": f"{c}-run", "condition": c, "split": report.CATEGORY_SPLIT, "mode": m, "metric": k,
               "value": str(v)} for c, m in (("C", "decision"), ("L", "decision"), ("R", "explanation"))
              for k, v in metrics.items()]  # fmt: skip
    targets = [{"benchmark": "beavertails_30k_test", "model": "ThinkGuard", "metric": m, "value": v,
                "source": "Table 3 p.1"} for m, v in (("Macro F1", "77.5"), ("Accuracy", "81.6"))]  # fmt: skip
    lines = report.categories(scores, targets).splitlines()
    assert "| C | 62.3 | 46.7 | 77.5 | C-run |" in lines and "| L | 62.3 | 46.7 | - | L-run |" in lines
    assert not any(line.startswith("| R |") for line in lines)  # an explanation run is not scored here
    assert "| self_harm | 19 | 64.7 | 64.7 |" in lines


def test_all_regenerates_the_committed_tables(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    for name in ("scores.csv", "paired_diffs.csv", "paper_targets.csv"):
        shutil.copy(ROOT / "results" / name, tmp_path / name)
    report.main(["all"])
    assert capsys.readouterr().out == "PASS\n"
    for out, _, _ in report.CSV_TABLES.values():
        committed = (ROOT / "results" / out).read_bytes().replace(b"\r\n", b"\n")  # a Windows checkout may add \r
        assert (tmp_path / out).read_bytes() == committed, out


def test_adaptation_table_rows_and_the_e_ar_minus_c_pair():
    metrics = dict(zip(report.REPRO_METRICS, (0.862, 0.869, 0.855, 0.862, 0.943), strict=True))
    metrics |= {"coverage": 1.0, "lenient.coverage": 1.0}
    scores = [{"run_id": f"{c}-run", "condition": c, "split": "test_wildguardtest", "mode": "decision", "metric": k,
               "value": str(v)} for c in ("E-SSD", "L", "C", "E-AR") for k, v in metrics.items()]  # fmt: skip
    diffs = [{"split": "test_wildguardtest", "a": a, "b": b, "metric": "lenient.unsafe_f1", "diff": "0.01",
              "ci_low": "-0.005", "ci_high": "0.025"} for a, b in (("C", "L"), ("E-AR", "C"))]  # fmt: skip
    lines = report.adaptation(scores, diffs).splitlines()
    rows = [line.split(" | ")[0] for line in lines if line.startswith("| ") and line.endswith("-run |")]
    assert rows == ["| C", "| E-AR", "| E-SSD"]  # in ADAPTED order; L is not part of question 4
    assert "| C | 86.2 | 86.9 | 85.5 | 86.2 | 94.3 | 0.0 / 0.0 | C-run |" in lines
    assert [line for line in lines if " - " in line] == ["| wildguardtest | E-AR - C | +1.0 | [-0.5, +2.5] |"]


def test_performance_rows_speedup_memory_and_acceptance():
    manifest = {"run_id": "bench", "config": {"split": "validation", "mode": "decision", "repeats": 2,
                "draft_tokens": [None, 2]}, "environment": {"gpu": "NVIDIA L4", "torch": "2.8.0",
                "transformers": "4.57.1"}}  # fmt: skip
    gib = 2**30
    timing = {None: (100, 80, 10, 0), 2: (50, 40, 4, 8)}  # e2e_ms, model_ms, forwards_full, forwards_draft
    records = [{"example_id": e, "repeat": r, "attention": "sdpa", "draft_tokens": k, "e2e_ms": t[0], "model_ms": t[1],
                "tokens": 10, "forwards_full": t[2], "forwards_draft": t[3], "allocated": gib,
                "peak_allocated": 2 * gib, "peak_reserved": 3 * gib}
               for e in ("a", "b") for r in (0, 1) for k, t in timing.items()]  # fmt: skip
    lines = report.performance([(manifest, records)]).splitlines()
    assert "### W1: validation decision, 2 rows x 2 repeats" in lines
    assert "| greedy (E-AR) | 4 | 100 | 100 | 80 | 80 | 1.00 | 1.00 | 125.0 | 2.00 | 3.00 | 1.00 | - | - | - |" in lines
    # E-SSD: 40 tokens from 16 full forwards and 32 drafts: 24 drafts accepted (75%), 8 rejected
    assert "| E-SSD k=2 | 4 | 50 | 50 | 40 | 40 | 2.00 | 2.00 | 250.0 | 2.00 | 3.00 | 1.00 | 75.0 | 2.50 | 8 |" in lines
