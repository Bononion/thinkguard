"""Generate predictions for one condition on one split (#9), behind the test-set firewall (protocol.md).

Run from the repo root: python -m thinkguard.evaluate --config configs/eval/<x>.yaml [--resume runs/<id>]
Writes runs/<id>/manifest.json and runs/<id>/predictions.jsonl (thinkguard.evaluation.generate.predict). --resume goes
on in an interrupted run's directory; start_run refuses it if the code, config, packages or GPU model differ.
Every check runs before the model loads.
"""

import argparse
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

from thinkguard import registry, runs
from thinkguard.config import load
from thinkguard.data.manifest import MANIFESTS, load_split
from thinkguard.evaluation.generate import predict
from thinkguard.models import load_condition
from thinkguard.paths import ROOT
from thinkguard.prompts import encode

FROZEN = ROOT / "configs/frozen"
MODES = ("decision", "explanation")  # where generation stops; the prompt is always prompts' infer mode


@dataclass(frozen=True)
class EvalConfig:
    condition: str  # an entry of configs/experiment_registry.yaml
    split: str  # a manifest in data/manifests/
    mode: str
    max_new_tokens: int
    batch_size: int
    exit: int | None = None  # E-SSD's exit h (protocol.md, Conditions): only for a self_speculative condition
    draft_tokens: int | None = None  # and its draft length k

    def __post_init__(self):
        """Raises ValueError for a condition not in the registry, a split without a manifest, a mode not in MODES,
        or a max_new_tokens or batch_size that is not positive. A condition whose registry decode is
        self_speculative needs a positive exit and draft_tokens and batch_size 1 (transformers' assisted generation
        runs one prompt at a time); any other condition must leave exit and draft_tokens unset.
        """
        entries = registry.load()
        if self.condition not in entries:
            raise ValueError(f"condition {self.condition!r} is not in {registry.REGISTRY}")
        hk = (self.exit, self.draft_tokens)
        if entries[self.condition].decode == "self_speculative":
            if None in hk or min(hk) < 1 or self.batch_size != 1:
                raise ValueError(f"{self.condition} decodes self-speculatively: it needs exit, draft_tokens >= 1 and "
                                 "batch_size 1")  # fmt: skip
        elif hk != (None, None):
            raise ValueError(f"{self.condition} decodes greedily: exit and draft_tokens are for self_speculative only")
        if not (MANIFESTS / f"{self.split}.json").is_file():
            raise ValueError(f"split {self.split!r} has no manifest in {MANIFESTS}")
        if self.mode not in MODES:
            raise ValueError(f"mode {self.mode!r} is not one of {MODES}")
        if self.max_new_tokens <= 0 or self.batch_size <= 0:
            raise ValueError("max_new_tokens and batch_size must be positive")


def check_firewall(config_path, split, frozen=FROZEN):
    """Returns if split is not a test split (test_*), or if config_path is under frozen and committed unchanged (git
    tracks it and git status prints nothing for it) and the code is committed (not runs.dirty()). Raises ValueError
    otherwise.
    """
    if not split.startswith("test_"):
        return
    path = Path(config_path).resolve()
    if not path.is_relative_to(Path(frozen).resolve()):
        raise ValueError(f"{split}: a test split needs a config under {frozen}, not {config_path}")
    git = ["git", "-C", str(frozen)]
    tracked = subprocess.run([*git, "ls-files", "--error-unmatch", str(path)], capture_output=True).returncode == 0
    status = subprocess.run([*git, "status", "--porcelain", "--", str(path)], capture_output=True, text=True)
    if not tracked or status.returncode or status.stdout.strip():
        raise ValueError(f"{split}: {config_path} is not committed unchanged")
    if runs.dirty():
        raise ValueError(f"{split}: a test split needs committed code, and git status shows changes")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate predictions for one condition on one split.")
    parser.add_argument("--config", required=True, help="an EvalConfig YAML file")
    parser.add_argument("--resume", type=Path, help="the runs/<id> directory of an interrupted run of this config")
    parser.add_argument("--adapter", type=Path, help="a checkpoint directory instead of the registry's adapter")
    args = parser.parse_args(argv)
    config = load(args.config, EvalConfig)
    if args.adapter and config.split.startswith("test_"):  # a test split runs only registered, frozen checkpoints
        raise ValueError(f"{config.split}: --adapter is not allowed on a test split")
    adapter = args.adapter and str(args.adapter.resolve())
    entry = registry.load()[config.condition]
    if entry.parent is not None and not (adapter or entry.adapter):  # else it would score the parent as this entry
        raise ValueError(f"{config.condition} has no adapter in the registry: pass --adapter <checkpoint dir>")
    check_firewall(args.config, config.split)
    examples = load_split(config.split)
    prompts = [encode(e, "infer").input_ids for e in examples]
    with runs.start_run("eval", config, splits=(config.split,), parent=adapter, run_dir=args.resume) as run_dir:
        print(run_dir, flush=True)  # the id for --resume and report scores
        model = load_condition(replace(entry, adapter=adapter) if adapter else entry)
        predict(model, [e.example_id for e in examples], prompts, config, run_dir / "predictions.jsonl")


if __name__ == "__main__":
    main()
