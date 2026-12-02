"""Exit diagnostics (#70) of one checkpoint on the validation split: teacher-forced agreement per exit and segment,
and self-speculative drafting replayed on the checkpoint's own stored greedy outputs. No generation.

Run from the repo root: python -m thinkguard.diagnose --condition C --predictions <file> --exits 8 16 24
    [--adapter <checkpoint dir>] [--draft-tokens 2 4] [--batch-size 8]
--predictions is predict's output of this checkpoint on validation: an evaluate run's predictions.jsonl, or a training
run's validation/step-<n>.jsonl. --batch-size is the rows per forward: 8 ran out of memory on an L4 (22 GiB).
Writes $THINKGUARD_RUNS/<id>/manifest.json and exit_diagnostics.json.
"""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from thinkguard import runs
from thinkguard.data.manifest import load_split
from thinkguard.evaluation.agreement import agreement, drafting, output_matches
from thinkguard.models import checkpoint, load_condition
from thinkguard.prompts import encode

SPLIT = "validation"


@dataclass(frozen=True)
class DiagnoseConfig:
    condition: str
    adapter: str | None
    predictions_sha256: str
    exits: tuple[int, ...]
    draft_tokens: tuple[int, ...]
    batch_size: int


def diagnose(model, examples, outputs, exits, draft_tokens, batch_size=8):
    """{exit: {agreement: agreement's counts, drafting: {k: [accepted, drafted, rounds] summed over outputs}}};
    outputs are the model's greedy generated_ids, one per example; batch_size rows go through each forward.
    """
    agree = agreement(model, examples, exits, batch_size)
    prompts = [encode(e, "infer").input_ids for e in examples]
    matches = output_matches(model, prompts, outputs, exits, batch_size)
    return {
        h: {"agreement": agree[h],
            "drafting": {k: [sum(c) for c in zip(*(drafting(m, k) for m in matches[h]), strict=True)]
                         for k in draft_tokens}}
        for h in exits
    }  # fmt: skip


def main(argv=None):
    parser = argparse.ArgumentParser(description="Exit agreement and drafting of one checkpoint on validation.")
    parser.add_argument("--condition", required=True)
    parser.add_argument("--adapter", type=Path, help="a checkpoint directory instead of the registry's adapter")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--exits", type=int, nargs="+", required=True)
    parser.add_argument("--draft-tokens", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--batch-size", type=int, default=8, help="rows per forward (8 ran out of memory on an L4)")
    args = parser.parse_args(argv)
    entry = checkpoint(args.condition, args.adapter)
    data = args.predictions.read_bytes()
    outputs = {r["example_id"]: r["generated_ids"] for r in map(json.loads, data.decode("utf-8").splitlines())}
    examples = load_split(SPLIT)
    if set(outputs) != {e.example_id for e in examples}:
        raise ValueError(f"{args.predictions}: its example ids are not the {SPLIT} split's")
    config = DiagnoseConfig(
        args.condition, args.adapter and entry.adapter, hashlib.sha256(data).hexdigest(), tuple(args.exits),
        tuple(args.draft_tokens), args.batch_size,
    )  # fmt: skip
    with runs.start_run("diagnose", config, splits=(SPLIT,), parent=config.adapter) as run_dir:
        print(run_dir, flush=True)
        ordered = [outputs[e.example_id] for e in examples]
        model = load_condition(entry)
        result = diagnose(model, examples, ordered, config.exits, config.draft_tokens, config.batch_size)
        (run_dir / "exit_diagnostics.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
