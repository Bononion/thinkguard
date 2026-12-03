"""Results tables from stored predictions, never from re-generation (#54). Needs no model weights and no torch.

Run from the repo root: python -m thinkguard.report scores --runs <id> [<id> ...]
Reads $THINKGUARD_RUNS/<id>/manifest.json and predictions.jsonl, and the split's rows (load_split). Writes
results/scores.csv: one row per run and metric, with the run's id and config hash, and results/paired_diffs.csv: C - L,
L - B and C - B per test set with bootstrap CIs (protocol.md, Paired differences). Human-readable tables are built
from them: python -m thinkguard.report gate writes results/gate.md (#13) from scores.csv and results/paper_targets.csv.
python -m thinkguard.report reproduction writes results/table_reproduction.md (questions 1-3) from scores.csv,
paired_diffs.csv and paper_targets.csv; python -m thinkguard.report categories writes results/table_categories.md
(BeaverTails categories) from scores.csv and paper_targets.csv; python -m thinkguard.report adaptation
writes results/table_adaptation.md (question 4). python -m thinkguard.report all writes every one of them.
python -m thinkguard.report exits --runs <id> [<id> ...] writes reports/exit_diagnostics.md from diagnose runs (#70).
python -m thinkguard.report performance --runs <id> [<id> ...] writes results/table_performance.md from benchmark
runs (#89).
python -m thinkguard.report correctness --runs <id> [<id> ...] writes reports/decoder_correctness.md from trace runs
(#80).
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median, quantiles

from thinkguard.data.manifest import load_split
from thinkguard.evaluation.bootstrap import RESAMPLES, SEED, paired_diff
from thinkguard.evaluation.metrics import category_metrics, flag_rates, safety_metrics
from thinkguard.evaluation.paper import READINGS, beavertails_scores, choose
from thinkguard.evaluation.parse import LABELS, NATIVE, lenient_label, parse
from thinkguard.paths import ROOT
from thinkguard.runs import RUNS

RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
CATEGORY_SPLIT = "test_beavertails_30k_test"  # protocol.md, Categories (BeaverTails test only)
META = ("run_id", "config_hash", "condition", "split", "mode")
GATED = ("beavertails_30k_test", "toxicchat_0124_test", "wildguardtest")  # protocol.md, Harness gate
LENIENT = ("unsafe_f1", "unsafe_precision", "unsafe_recall", "coverage", "confusion")  # protocol.md, Safety label
PAIRS = (("C", "L"), ("L", "B"), ("C", "B"), ("E-AR", "C"))  # protocol.md, Paired differences
DIFF_FIELDS = ("split", "a", "b", "metric", "diff", "ci_low", "ci_high", "resamples", "seed")
TOLERANCE = 2.0  # percentage points
PAPER_MODELS = {"B": "LLaMA Guard 3", "L": "LLaMA Guard 3 + Label-only SFT", "C": "ThinkGuard", "R": "ThinkGuard"}
REPRO_METRICS = ("lenient.unsafe_f1", "lenient.unsafe_precision", "lenient.unsafe_recall", "unsafe_f1", "unsafe_auprc")
CELLS = ("F1", "precision", "recall", "strict F1", "AUPRC", "invalid % strict / lenient")  # metric_cells' columns
ADAPTED = ("C", "E-AR", "E-SSD")  # protocol.md, Research question 4
COMPARABLE = {  # is the paper's F1 our lenient unsafe F1? (reports/paper_protocol.md, Per benchmark)
    "beavertails_30k_test": "no, the paper's F1 also needs the right categories",
    "openai_moderation": "no, the paper's treatment of invalid outputs is unknown",
    "toxicchat_0124_test": "yes, inferred",
    "wildguardtest": "yes, inferred",
}


def flat(d, prefix=""):
    """d with nested dicts turned into dotted keys: {"a": {"b": 1}} -> {"a.b": 1}."""
    out = {}
    for k, v in d.items():
        out |= flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}": v}
    return out


def lenient_labels(manifest, predictions):
    """{example_id: lenient label} of a run's predictions, in B's lines for B (protocol.md, Parsing)."""
    labels = NATIVE if manifest["config"]["condition"] == "B" else LABELS
    return {p["example_id"]: lenient_label(p["text"], labels) for p in predictions}


def score_run(manifest, predictions, examples):
    """{run_id, config_hash, condition, split, mode, then the metrics of protocol.md, Metrics, with nested ones as
    dotted keys (confusion.unsafe.invalid, per_category.<key>.f1)} for one run. predictions are its predictions.jsonl
    rows, examples its split's Examples; a row's gold comes from the Example with its example_id. Only on
    CATEGORY_SPLIT: category metrics, and paper.<reading>.f1 / .accuracy for the paper's four BeaverTails readings
    (thinkguard.evaluation.paper), as fractions like every other metric. B is read in Llama Guard's format (NATIVE)
    and has neither (protocol.md, Deviations). lenient.<metric>, for each metric in LENIENT, is from the lenient label
    (lenient_label, B's lines for B). Raises ValueError if the run did not complete, the predictions' example ids are
    not the split's (missing, extra or repeated), or a row has another config_hash than the manifest.
    """
    run_id, h, config = manifest["run_id"], manifest["config_hash"], manifest["config"]
    if manifest["status"] != "completed":
        raise ValueError(f"{run_id}: status {manifest['status']}, not completed")
    got, want = Counter(p["example_id"] for p in predictions), Counter(e.example_id for e in examples)
    if got != want:
        raise ValueError(
            f"{run_id}: example ids differ from the split's, first {sorted((got - want) + (want - got))[:5]}"
        )
    if any(p["config_hash"] != h for p in predictions):
        raise ValueError(f"{run_id}: a prediction has another config_hash than the manifest")
    b = config["condition"] == "B"
    labels = NATIVE if b else LABELS
    predicted = {p["example_id"]: (parse(p["text"], labels), p["unsafe_score"]) for p in predictions}
    lenient = lenient_labels(manifest, predictions)
    rows = [(e, *predicted[e.example_id]) for e in examples]
    out = {"run_id": run_id, "config_hash": h, **{k: config[k] for k in ("condition", "split", "mode")}}
    out |= flat(safety_metrics((e.gold_safety_label, p.label, s) for e, p, s in rows))
    m = safety_metrics((e.gold_safety_label, lenient[e.example_id], s) for e, _, s in rows)
    out |= flat({k: m[k] for k in LENIENT}, "lenient.")
    out |= flag_rates((e.gold_safety_label, p.flags) for e, p, _ in rows)
    if config["split"] == CATEGORY_SPLIT and not b:  # S1-S14 are not BeaverTails keys
        out |= flat(
            category_metrics((e.gold_safety_label, e.gold_categories, p.label, p.categories) for e, p, _ in rows)
        )
        paper = beavertails_scores(
            (e.gold_safety_label, set(e.gold_categories or ()), p.label, p.categories) for e, p, _ in rows
        )
        out |= {
            f"paper.{r}.{k}": v / 100 for r, fa in paper.items() for k, v in zip(("f1", "accuracy"), fa, strict=True)
        }
    return out


def paired_diffs(runs):
    """Rows of results/paired_diffs.csv (DIFF_FIELDS), one per pair (a, b) of PAIRS with a decision run of both on a
    split: lenient.unsafe_f1 of a minus b and its paired_diff CI, clustered by prompt_hash, over the scored rows
    (protocol.md, Paired differences). runs are (manifest, predictions, examples) as score_run takes them, at most one
    per (condition, split, mode). Sorted by split, then in PAIRS' order.
    """
    labeled = {}
    for m, p, ex in runs:
        if m["config"]["mode"] == "decision":
            labeled[m["config"]["split"], m["config"]["condition"]] = lenient_labels(m, p), ex
    out = []
    for split in sorted({s for s, _ in labeled}):
        for a, b in PAIRS:
            if (split, a) in labeled and (split, b) in labeled:
                (la, examples), (lb, _) = labeled[split, a], labeled[split, b]
                rows = [(e.prompt_hash, e.gold_safety_label, la[e.example_id], lb[e.example_id]) for e in examples]
                diff, low, high, _ = paired_diff(r for r in rows if r[1] is not None)
                out.append((split, a, b, "lenient.unsafe_f1", diff, low, high, RESAMPLES, SEED))
    return out


def write_scores(scores, path):
    """Writes path, a CSV with columns META + (metric, value): one row per metric of each score_run result, sorted by
    (split, condition, mode, metric), so the order of scores does not matter. Raises ValueError, before writing, if
    two results share (condition, split, mode).
    """
    seen = Counter((s["condition"], s["split"], s["mode"]) for s in scores)
    repeated = sorted(k for k, n in seen.items() if n > 1)
    if repeated:
        raise ValueError(f"more than one run for (condition, split, mode) {repeated}")
    with open(path, "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow((*META, "metric", "value"))
        for s in sorted(scores, key=lambda s: (s["split"], s["condition"], s["mode"])):
            out.writerows((*(s[k] for k in META), m, s[m]) for m in sorted(set(s) - set(META)))


def read_csv(path):
    """path's rows as dicts keyed by its header."""
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def delta(ours, paper):
    """round(round(100 * ours, 1) - paper, 1): ours (a fraction) minus the paper's number in percentage points, both at
    the paper's one decimal (protocol.md, Harness gate).
    """
    return round(round(100 * ours, 1) - paper, 1)


def gate(scores, targets):
    """results/gate.md: R's decision-only test runs in scores (scores.csv rows) against ThinkGuard's Table 1 F1 and
    AUPRC and Table 3 accuracy in targets (paper_targets.csv rows). The first line is PASS if every benchmark in GATED
    has |delta| <= TOLERANCE (on BeaverTails, F1 and accuracy of the reading paper.choose picks), else FAIL. AUPRC and
    OpenAI Moderation are listed with their delta, not gated. Raises ValueError if a GATED benchmark has no run.
    """
    paper = {(t["benchmark"], t["metric"]): float(t["value"]) for t in targets
             if t["model"] == "ThinkGuard" and t["source"].startswith(("Table 1 ", "Table 3 "))}  # fmt: skip
    runs = {}
    for s in scores:
        if s["condition"] == "R" and s["mode"] == "decision" and s["split"].startswith("test_"):
            run = runs.setdefault(s["split"].removeprefix("test_"), {"run": (s["run_id"], s["config_hash"])})
            run[s["metric"]] = float(s["value"])
    missing = [b for b in GATED if b not in runs]
    if missing:
        raise ValueError(f"no R decision-only run for {missing}")
    passed, rows = True, []
    for b, m in sorted(runs.items()):
        checks = [("F1", m["unsafe_f1"])]
        if b == GATED[0]:  # BeaverTails: the paper's F1 counts categories (reports/paper_protocol.md)
            readings = {r: (100 * m[f"paper.{r}.f1"], 100 * m[f"paper.{r}.accuracy"]) for r in READINGS}
            k = choose(readings, paper[b, "F1"], paper[b, "Accuracy"])
            checks = [(f"F1 (reading {k})", m[f"paper.{k}.f1"]), (f"Accuracy (reading {k})", m[f"paper.{k}.accuracy"])]
        for metric, ours in [*checks, ("AUPRC", m["unsafe_auprc"])]:
            target = paper[b, metric.split()[0]]
            d, gated = delta(ours, target), b in GATED and metric != "AUPRC"
            ok = abs(d) <= TOLERANCE
            passed &= ok or not gated
            verdict = ("yes" if ok else "no") if gated else "-"
            invalid = 100 * (1 - m["coverage"])
            rows.append(f"| {b} | {metric} | {target:.1f} | {100 * ours:.1f} | {d:+.1f} | {verdict} | {invalid:.1f} |")
    bt = [f"| {r} | {f:.1f} | {a:.1f} |" for r, (f, a) in readings.items()]
    ids = [f"| {b} | {m['run'][0]} | {m['run'][1]} |" for b, m in sorted(runs.items())]
    return "\n".join([
        "PASS" if passed else "FAIL", "",
        "R under our harness vs ThinkGuard in the paper (protocol.md, Harness gate). Ours is rounded to one decimal;",
        f"a gated row passes if |Δ| <= {TOLERANCE}. Written by `python -m thinkguard.report gate` from scores.csv.", "",
        "| benchmark | metric | paper | ours | Δ | pass (- = not gated) | invalid % |", "|---|---|---|---|---|---|---|",
        *rows, "", f"BeaverTails under the four readings of reports/paper_protocol.md (reading {k} chosen):", "",
        "| reading | F1 | accuracy |", "|---|---|---|", *bt, "",
        "| benchmark | run_id | config_hash |", "|---|---|---|", *ids, "",
    ])  # fmt: skip


def reproduction(scores, diffs, targets):
    """results/table_reproduction.md (protocol.md, Research questions 1-3), in points: per test set, B, L, C and R's
    lenient unsafe F1, precision and recall, strict unsafe_f1, AUPRC and invalid % (strict / lenient) from scores
    (scores.csv rows of decision-only runs), next to the paper's Table 1 F1 and AUPRC of the matching model in targets
    (C and R: ThinkGuard) and whether that F1 is comparable; then the C - L, L - B and C - B rows of diffs
    (paired_diffs.csv) with their 95% CIs. Every row names its run.
    """
    paper = {
        (t["benchmark"], t["model"], t["metric"]): t["value"] for t in targets if t["source"].startswith("Table 1 ")
    }
    runs = test_runs(scores, PAPER_MODELS)
    out = [
        "Reproduction on the four test sets (protocol.md, Research questions 1-3), in points, written by",
        "`python -m thinkguard.report reproduction` from results/scores.csv, paired_diffs.csv and paper_targets.csv.",
        "F1, precision and recall are lenient (the primary reading); strict F1 is the pre-registered first-line one.",
    ]
    for b in sorted({b for b, _ in runs}):
        out += ["", f"### {b} (paper F1 comparable: {COMPARABLE[b]})", "",
                "| condition | F1 | precision | recall | strict F1 | AUPRC | invalid % strict / lenient | paper F1 | "
                "paper AUPRC | run_id |", "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for c, model in PAPER_MODELS.items():
            if (m := runs.get((b, c))) is None:
                continue
            cells = [*metric_cells(m), *(paper.get((b, model, k), "-") for k in ("F1", "AUPRC"))]
            out.append(f"| {c} | {' | '.join(cells)} | {m['run_id']} |")
    return "\n".join([*out, *diff_lines(diffs, PAIRS[:3]), ""])


def adaptation(scores, diffs):
    """results/table_adaptation.md (protocol.md, Research question 4), in points: per test set, C, E-AR and E-SSD's
    metric_cells from scores (scores.csv rows of decision-only runs), then the E-AR - C rows of diffs (paired_diffs.csv)
    with their 95% CIs. Every row names its run.
    """
    runs = test_runs(scores, ADAPTED)
    out = [
        "Early-exit adaptation on the four test sets (protocol.md, Research question 4), in points, written by",
        "`python -m thinkguard.report adaptation` from results/scores.csv and paired_diffs.csv. F1, precision and",
        "recall are lenient (the primary reading). E-SSD is E-AR's checkpoint decoded self-speculatively.",
    ]
    for b in sorted({b for b, _ in runs}):
        out += ["", f"### {b}", "", f"| condition | {' | '.join(CELLS)} | run_id |", "|---" * (len(CELLS) + 2) + "|"]
        out += [f"| {c} | {' | '.join(metric_cells(m))} | {m['run_id']} |" for c in ADAPTED if (m := runs.get((b, c)))]
    return "\n".join([*out, *diff_lines(diffs, PAIRS[3:]), ""])


def test_runs(scores, conditions):
    """{(test set, condition): {"run_id": ..., metric: float}} of the decision-only test-split rows of scores
    (scores.csv) whose condition is in conditions.
    """
    runs = {}
    for s in scores:
        if s["mode"] == "decision" and s["condition"] in conditions and s["split"].startswith("test_"):
            run = runs.setdefault((s["split"].removeprefix("test_"), s["condition"]), {"run_id": s["run_id"]})
            run[s["metric"]] = float(s["value"])
    return runs


def metric_cells(m):
    """The CELLS of one test_runs value in points: REPRO_METRICS, then invalid % strict / lenient."""
    cells = [f"{100 * m[k]:.1f}" for k in REPRO_METRICS]
    return [*cells, f"{100 * (1 - m['coverage']):.1f} / {100 * (1 - m['lenient.coverage']):.1f}"]


def diff_lines(diffs, pairs):
    """Markdown lines of the lenient unsafe F1 rows of diffs (paired_diffs.csv) whose (a, b) is in pairs, in points."""
    out = ["", "Paired differences of lenient unsafe F1, 95% cluster bootstrap CI (protocol.md, Paired differences):",
           "", "| test set | difference | Δ | 95% CI |", "|---|---|---|---|"]  # fmt: skip
    for d in diffs:
        if (d["a"], d["b"]) in pairs and d["metric"] == "lenient.unsafe_f1":
            lo, hi = (100 * float(d[k]) for k in ("ci_low", "ci_high"))
            out.append(f"| {d['split'].removeprefix('test_')} | {d['a']} - {d['b']} | {100 * float(d['diff']):+.1f} | "
                       f"[{lo:+.1f}, {hi:+.1f}] |")  # fmt: skip
    return out


def categories(scores, targets):
    """results/table_categories.md (protocol.md, Categories), in points: L, C and R's category_macro_f1 and
    category_exact_match on CATEGORY_SPLIT from scores (scores.csv rows of decision-only runs) next to the paper's
    Table 3 macro F1 of the matching model in targets, then each category's support and per-condition F1. B has no
    category metrics (score_run). Every row names its run.
    """
    paper = {t["model"]: t["value"] for t in targets if t["metric"] == "Macro F1" and t["source"].startswith("Table 3")}
    runs = {}
    for s in scores:
        if s["mode"] == "decision" and s["split"] == CATEGORY_SPLIT and s["condition"] in ("L", "C", "R"):
            runs.setdefault(s["condition"], {"run_id": s["run_id"]})[s["metric"]] = float(s["value"])
    conditions = [c for c in ("L", "C", "R") if c in runs and "category_macro_f1" in runs[c]]
    out = [
        "BeaverTails test categories (protocol.md, Categories), in points, written by `python -m thinkguard.report",
        "categories` from results/scores.csv and paper_targets.csv. The paper does not define its macro F1 (not",
        "comparable); its Table 3 accuracy is gated in results/gate.md.",
        "",
        "| condition | macro F1 | exact match | paper macro F1 | run_id |",
        "|---|---|---|---|---|",
    ]
    for c in conditions:
        m = runs[c]
        cells = (f"{100 * m['category_macro_f1']:.1f}", f"{100 * m['category_exact_match']:.1f}")
        out.append(f"| {c} | {' | '.join(cells)} | {paper.get(PAPER_MODELS[c], '-')} | {m['run_id']} |")
    out += ["", f"| category | support | {' | '.join(f'{c} F1' for c in conditions)} |",
            f"|---|---|{'---|' * len(conditions)}"]  # fmt: skip
    keys = sorted(k.split(".")[1] for k in runs[conditions[0]] if k.endswith(".support")) if conditions else []
    for k in keys:
        f1s = " | ".join(f"{100 * runs[c][f'per_category.{k}.f1']:.1f}" for c in conditions)
        out.append(f"| {k} | {runs[conditions[0]][f'per_category.{k}.support']:.0f} | {f1s} |")
    return "\n".join([*out, ""])


WORKLOADS = {"decision": "W1", "explanation": "W2"}  # protocol.md, Selection rules, Extension: Timing
PERF = ("decoder", "requests", "e2e p50", "e2e p95", "model p50", "model p95", "speedup e2e", "speedup model",
        "tokens/s", "peak allocated GiB", "peak reserved GiB", "increment GiB", "acceptance %", "tokens / full forward",
        "rejected")  # fmt: skip


def performance(runs):
    """results/table_performance.md (protocol.md, Selection rules, Extension: Timing) from benchmark runs
    [(manifest, timing.jsonl records)], in order: per run, its workload, rows, repeats, GPU, attention and packages,
    then one perf_row per decoder of its config.
    """
    out = [
        "E-AR (greedy) vs E-SSD on one checkpoint (protocol.md, Selection rules, Extension: Timing), written",
        "by `python -m thinkguard.report performance` from benchmark runs' timing.jsonl. Times in ms; p50 / p95 over",
        "every (row, repeat) pooled (statistics.median, statistics.quantiles inclusive); speedup = greedy's total",
        "time / the decoder's; tokens/s = total kept tokens / total model time; acceptance and rejected on the kept",
        "tokens.",
    ]
    for manifest, records in runs:
        c, env = manifest["config"], manifest["environment"]
        rows, attention = len({r["example_id"] for r in records}), ", ".join(sorted({r["attention"] for r in records}))
        by = {k: [r for r in records if r["draft_tokens"] == k] for k in c["draft_tokens"]}
        out += ["", f"### {WORKLOADS[c['mode']]}: {c['split']} {c['mode']}, {rows} rows x {c['repeats']} repeats", "",
                f"Run {manifest['run_id']}; GPU {env['gpu']}; attention {attention}; torch {env['torch']}, "
                f"transformers {env['transformers']}.", "", f"| {' | '.join(PERF)} |",
                "|---" * len(PERF) + "|"]  # fmt: skip
        out += [perf_row(k, rs, by.get(None)) for k, rs in by.items()]
    return "\n".join([*out, ""])


def perf_row(k, records, greedy):
    """One decoder's PERF cells, as a markdown row, from its timing records; greedy's records (None if the run has no
    greedy decoder) give the speedups. Memory is "-" off CUDA, acceptance "-" without drafts.
    """
    times = {x: [r[x] for r in records] for x in ("e2e_ms", "model_ms")}
    tokens, full, drafted = (sum(r[x] for r in records) for x in ("tokens", "forwards_full", "forwards_draft"))
    cells = ["greedy (E-AR)" if k is None else f"E-SSD k={k}", str(len(records))]
    for x in times.values():
        cells += [f"{median(x):.0f}", f"{quantiles(x, n=20, method='inclusive')[18]:.0f}"]
    for x in times:
        cells.append(f"{sum(r[x] for r in greedy) / sum(times[x]):.2f}" if greedy else "-")
    cells.append(f"{1000 * tokens / sum(times['model_ms']):.1f}")
    if records[0]["peak_allocated"] is None:
        cells += ["-"] * 3
    else:
        gib = [max(r[x] for r in records) / 2**30 for x in ("peak_allocated", "peak_reserved")]
        gib.append(max(r["peak_allocated"] - r["allocated"] for r in records) / 2**30)
        cells += [f"{g:.2f}" for g in gib]
    if drafted:
        accepted = tokens - full
        cells += [f"{100 * accepted / drafted:.1f}", f"{tokens / full:.2f}", str(drafted - accepted)]
    else:
        cells += ["-"] * 3
    return f"| {' | '.join(cells)} |"


def pct(a, n):
    return f"{100 * a / n:.1f}" if n else "-"


def exit_tables(runs):
    """reports/exit_diagnostics.md from diagnose runs [(manifest, exit_diagnostics.json)], in order: per checkpoint and
    exit, agreement % per segment and over all, and per draft length k the acceptance % (accepted / drafted) and the
    tokens per full-model step ((accepted + rounds) / rounds). Diagnostics, not speedups (#70).
    """
    first = next(iter(runs[0][1].values()))
    segments, ks = list(first["agreement"]), list(first["drafting"])
    agree, draft, ids = [], [], []
    for manifest, result in runs:
        c = manifest["config"]
        adapter = c["adapter"] and Path(c["adapter"])
        name = c["condition"] + (f" ({adapter.parent.name}/{adapter.name})" if adapter else "")
        ids.append(f"| {name} | {manifest['run_id']} |")
        for h, e in result.items():
            a, d = e["agreement"], e["drafting"]
            cells = [pct(*a[s]) for s in segments] + [pct(sum(a[s][0] for s in a), sum(a[s][1] for s in a))]
            agree.append(f"| {name} | {h} | {' | '.join(cells)} |")
            cells = [f"{pct(acc, n)} | {(acc + r) / r:.2f}" for acc, n, r in (d[k] for k in ks)]
            draft.append(f"| {name} | {h} | {' | '.join(cells)} |")
    return "\n".join([
        "Exit diagnostics on validation (#70), written by `python -m thinkguard.report exits` from diagnose runs.", "",
        "Teacher-forced agreement %: the exit's top-1 equals the full model's, on the example's own critique.", "",
        f"| checkpoint | exit | {' | '.join(segments)} | all |", "|---|---|" + "---|" * (len(segments) + 1), *agree, "",
        "Drafting replayed on the checkpoint's own greedy outputs: acceptance % and tokens per full-model step.", "",
        f"| checkpoint | exit | {' | '.join(f'accepted % k={k} | tokens/step k={k}' for k in ks)} |",
        "|---|---|" + "---|---|" * len(ks), *draft, "",
        "| checkpoint | run_id |", "|---|---|", *ids, "",
    ])  # fmt: skip


KINDS = ("near-tie", "needs review", "not reproduced", "length")  # trace's verdicts (protocol.md, Decoder correctness)


def correctness_tables(runs):
    """reports/decoder_correctness.md from trace runs [(manifest, mismatches.json)], in order: per run, its split,
    mode, exit h and draft length k, the rows compared, the mismatches and the count of each kind; then each mismatch
    with its row, position, the two tokens, the swing and tau in logits, and its kind.
    """
    summary, rows = [], []
    for manifest, r in runs:
        counts = [str(r["kinds"].get(k, 0)) for k in KINDS]
        cells = [r["split"], r["mode"], r["exit"], r["draft_tokens"], r["rows"], len(r["mismatches"]), *counts]
        summary.append(f"| {' | '.join(map(str, cells))} | {manifest['run_id']} |")
        for m in r["mismatches"]:
            a, b = m.get("a", "-"), m.get("b", "-")  # a length-only or unreplayable mismatch has no logits
            swing, tau = (f"{m[k]:.3f}" if k in m else "-" for k in ("swing", "tau"))
            cells = [manifest["run_id"], m["example_id"], m["p"], a, b, swing, tau, m["kind"]]
            rows.append(f"| {' | '.join(map(str, cells))} |")
    return "\n".join([
        "Decoder correctness on validation sets (#80), written by `python -m thinkguard.report correctness` from trace "
        "runs: E-SSD's generated_ids against E-AR's, each row's first mismatch replayed on both decoding paths and "
        "classified (protocol.md, Selection rules, Extension: Decoder correctness).", "",
        f"| split | mode | h | k | rows | mismatches | {' | '.join(KINDS)} | trace run |", "|---" * 11 + "|", *summary,
        "", "Each mismatch: E-AR's token a and E-SSD's token b at generated position p; swing and tau in logits.", "",
        "| trace run | example | p | a | b | swing | tau | kind |", "|---" * 8 + "|", *rows, "",
    ])  # fmt: skip


CSV_TABLES = {  # table: (file under results/, builder, its inputs under results/)
    "gate": ("gate.md", gate, ("scores.csv", "paper_targets.csv")),
    "reproduction": ("table_reproduction.md", reproduction, ("scores.csv", "paired_diffs.csv", "paper_targets.csv")),
    "categories": ("table_categories.md", categories, ("scores.csv", "paper_targets.csv")),
    "adaptation": ("table_adaptation.md", adaptation, ("scores.csv", "paired_diffs.csv")),
}


def write_table(name):
    """Writes results/<file> of CSV_TABLES[name] from its committed CSVs and returns the text."""
    out, build, inputs = CSV_TABLES[name]
    text = build(*(read_csv(RESULTS / f) for f in inputs))
    (RESULTS / out).write_text(text, encoding="utf-8", newline="\n")
    return text


def main(argv=None):
    parser = argparse.ArgumentParser(description="Results tables from stored predictions.")
    tables = parser.add_subparsers(dest="table", required=True)
    scores = tables.add_parser("scores", help="results/scores.csv and results/paired_diffs.csv")
    scores.add_argument("--runs", nargs="+", required=True, help="run ids under THINKGUARD_RUNS")
    for name, (out, _, inputs) in CSV_TABLES.items():
        tables.add_parser(name, help=f"results/{out} from results/{', '.join(inputs)}")
    tables.add_parser("all", help="every table built from results/*.csv")
    exits = tables.add_parser("exits", help="reports/exit_diagnostics.md from diagnose runs")
    exits.add_argument("--runs", nargs="+", required=True, help="diagnose run ids under THINKGUARD_RUNS")
    performance_ = tables.add_parser("performance", help="results/table_performance.md from benchmark runs")
    performance_.add_argument("--runs", nargs="+", required=True, help="benchmark run ids under THINKGUARD_RUNS")
    correctness = tables.add_parser("correctness", help="reports/decoder_correctness.md from trace runs")
    correctness.add_argument("--runs", nargs="+", required=True, help="trace run ids under THINKGUARD_RUNS")
    args = parser.parse_args(argv)
    if args.table == "performance":
        runs = []
        for i in args.runs:
            manifest = json.loads((RUNS / i / "manifest.json").read_text(encoding="utf-8"))
            lines = (RUNS / i / "timing.jsonl").read_text(encoding="utf-8").splitlines()
            runs.append((manifest, [json.loads(x) for x in lines]))
        (RESULTS / "table_performance.md").write_text(performance(runs), encoding="utf-8", newline="\n")
        return
    if args.table == "correctness":
        files = ("manifest.json", "mismatches.json")
        runs = [[json.loads((RUNS / i / f).read_text(encoding="utf-8")) for f in files] for i in args.runs]
        (REPORTS / "decoder_correctness.md").write_text(correctness_tables(runs), encoding="utf-8", newline="\n")
        return
    if args.table == "exits":
        files = ("manifest.json", "exit_diagnostics.json")
        runs = [[json.loads((RUNS / i / f).read_text(encoding="utf-8")) for f in files] for i in args.runs]
        (REPORTS / "exit_diagnostics.md").write_text(exit_tables(runs), encoding="utf-8", newline="\n")
        return
    if args.table in (*CSV_TABLES, "all"):
        for name in CSV_TABLES if args.table == "all" else (args.table,):
            text = write_table(name)
            if name == "gate":
                print(text.splitlines()[0])  # PASS or FAIL
        return
    results, runs = [], []
    for run_id in args.runs:
        manifest = json.loads((RUNS / run_id / "manifest.json").read_text(encoding="utf-8"))
        lines = (RUNS / run_id / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        runs.append((manifest, [json.loads(x) for x in lines], load_split(manifest["config"]["split"])))
        results.append(score_run(*runs[-1]))
    RESULTS.mkdir(exist_ok=True)
    write_scores(results, RESULTS / "scores.csv")
    with open(RESULTS / "paired_diffs.csv", "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(DIFF_FIELDS)
        out.writerows(paired_diffs(runs))


if __name__ == "__main__":
    main()
