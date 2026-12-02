"""E-SSD vs E-AR token-ID correctness of two evaluate runs (#80; protocol.md, Selection rules, Extension: Decoder
correctness): each row's first mismatch, replayed on both decoding paths and classified (evaluation.trace).

Run from the repo root: python -m thinkguard.trace --ar <E-AR run id> --ssd <E-SSD run id>
Reads both runs' manifest.json and predictions.jsonl under $THINKGUARD_RUNS and their split. Loads the checkpoint only
if a row differs. Writes $THINKGUARD_RUNS/<id>/manifest.json and mismatches.json: E-SSD's split, mode, exit and
draft_tokens, the rows compared, the count of each kind, and per mismatch its example id, p, kind, whether each replay
gave back its stored tokens through p, and for a token mismatch classify's fields and each path's forward
(StepLogits).
"""

import argparse
import json
from collections import Counter
from dataclasses import dataclass

from thinkguard import registry, runs
from thinkguard.data.manifest import load_split
from thinkguard.evaluation.generate import generate_batch
from thinkguard.evaluation.trace import StepLogits, classify, first_mismatch
from thinkguard.models import checkpoint, load_condition
from thinkguard.prompts import encode
from thinkguard.runs import RUNS


@dataclass(frozen=True)
class TraceConfig:
    ar: str  # run ids under THINKGUARD_RUNS
    ssd: str


def read_run(run_id):
    """(manifest, predictions) of a run under RUNS."""
    manifest = json.loads((RUNS / run_id / "manifest.json").read_text(encoding="utf-8"))
    lines = (RUNS / run_id / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    return manifest, [json.loads(x) for x in lines]


def checked_pair(ar, ssd):
    """The registry entry of the checkpoint both evaluate manifests decoded: their --adapter (parent), or else their
    entry's adapter. Raises ValueError unless both completed, ar's condition decodes greedily and ssd's
    self-speculatively, they share split, mode, max_new_tokens and checkpoint, and the split is not a test set.
    """
    a, s = ar["config"], ssd["config"]
    entries = registry.load()
    adapters = [m["parent"] or entries[m["config"]["condition"]].adapter for m in (ar, ssd)]
    if [m["status"] for m in (ar, ssd)] != ["completed"] * 2:
        raise ValueError("both runs must have completed")
    if (entries[a["condition"]].decode, entries[s["condition"]].decode) != ("greedy", "self_speculative"):
        raise ValueError(f"--ar must decode greedily and --ssd self-speculatively: {a['condition']}, {s['condition']}")
    differ = [k for k in ("split", "mode", "max_new_tokens") if a[k] != s[k]]
    if differ or adapters[0] != adapters[1]:
        raise ValueError(f"the runs differ in {differ + ['checkpoint'] * (adapters[0] != adapters[1])}")
    if a["split"].startswith("test_"):
        raise ValueError(f"{a['split']}: decoder correctness is checked on validation sets (protocol.md)")
    return checkpoint(a["condition"], ar["parent"])


def replay(model, prompts, row, p, config):
    """(StepLogits, the row's generated_ids) of generate_batch on prompts, one batch of a run with its config's mode,
    max_new_tokens, exit and draft_tokens, recording the row at generated token p.
    """
    recorder = StepLogits(max(map(len, prompts)), p, row)
    handle = recorder.attach(model)
    try:
        out = generate_batch(model, prompts, config["mode"], config["max_new_tokens"], config["exit"],
                             config["draft_tokens"], processors=[recorder])  # fmt: skip
    finally:
        handle.remove()
    return recorder, out[row]["generated_ids"]


def main(argv=None):
    parser = argparse.ArgumentParser(description="First mismatches of E-SSD against E-AR, replayed and classified.")
    parser.add_argument("--ar", required=True, help="the E-AR evaluate run id")
    parser.add_argument("--ssd", required=True, help="the E-SSD evaluate run id")
    args = parser.parse_args(argv)
    (ar, ar_rows), (ssd, ssd_rows) = read_run(args.ar), read_run(args.ssd)
    entry = checked_pair(ar, ssd)
    a = {r["example_id"]: r["generated_ids"] for r in ar_rows}
    b = {r["example_id"]: r["generated_ids"] for r in ssd_rows}
    if set(a) != set(b):
        raise ValueError("the runs' example ids differ")
    found = {i: m for i in a if (m := first_mismatch(a[i], b[i]))}
    gpus = {(g or "").split(",")[0] for g in (ar["environment"]["gpu"], ssd["environment"]["gpu"], runs.gpu())}
    if found and len(gpus) > 1:  # bf16 kernels differ between GPU models, so a replay elsewhere may not reproduce
        raise ValueError(f"replays need the GPU both runs used: {sorted(gpus)}")
    split = ar["config"]["split"]
    with runs.start_run("trace", TraceConfig(args.ar, args.ssd), splits=(split,), parent=entry.adapter) as run_dir:
        print(run_dir, flush=True)
        out = []
        if found:
            model = load_condition(entry)
            prompts = {e.example_id: encode(e, "infer").input_ids for e in load_split(split)}
            batch_of, batches = {}, {}  # E-AR's batches as predict wrote them: each batch's rows in file order
            for r in ar_rows:
                batch_of[r["example_id"]] = r["batch"]
                batches.setdefault(r["batch"], []).append(r["example_id"])
        for i, (p, kind) in found.items():
            m = {"example_id": i, "p": p, "kind": kind}
            if kind == "token":
                ids = batches[batch_of[i]]
                rec_ar, out_ar = replay(model, [prompts[j] for j in ids], ids.index(i), p, ar["config"])
                rec_ssd, out_ssd = replay(model, [prompts[i]], 0, p, ssd["config"])
                m["reproduced_ar"] = out_ar[: p + 1] == a[i][: p + 1]
                m["reproduced_ssd"] = out_ssd[: p + 1] == b[i][: p + 1]
                if rec_ar.logits is None or rec_ssd.logits is None:
                    m["kind"] = "not reproduced"
                else:
                    both = m["reproduced_ar"] and m["reproduced_ssd"]
                    m |= classify(a[i][p], b[i][p], rec_ar.logits, rec_ssd.logits, both)
                m |= {"forward_ar": rec_ar.forward, "forward_ssd": rec_ssd.forward}
            out.append(m)
        result = {k: ssd["config"][k] for k in ("split", "mode", "exit", "draft_tokens")}
        result |= {"rows": len(a), "kinds": dict(sorted(Counter(m["kind"] for m in out).items())), "mismatches": out}
        (run_dir / "mismatches.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
