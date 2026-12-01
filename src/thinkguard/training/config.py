"""The training config (protocol.md, Training): what may differ between runs. Fixed settings are in thinkguard.train."""

from dataclasses import dataclass, field

from thinkguard import registry
from thinkguard.data.manifest import MANIFESTS

MODES = {"train_label_category": "L", "train_critique": "C"}  # prompt contract mode -> condition


@dataclass(frozen=True)
class TrainConfig:
    mode: str  # a key of MODES
    train_split: str
    eval_split: str  # scored for checkpoint selection (protocol.md, Checkpoint selection)
    max_length: int
    lr: float
    epochs: int
    evals_per_epoch: int
    microbatch: int
    grad_accum: int
    seed: int
    exit_weights: dict[int, float] = field(default_factory=dict)  # E only: exit -> loss weight (protocol.md, Extension)
    parent: str = "B"  # registry entry to start from: a base gets a new LoRA, an entry's adapter is continued (E)

    def __post_init__(self):
        """Raises ValueError for a mode not in MODES, a split without a manifest, a test split, an lr that is not a
        float (YAML reads 2e-4 as a string; write 2.0e-4), a count that is not positive, or an exit that is not a
        positive int or whose weight is not a non-negative number, or a parent that is not a registry entry with a base
        (no parent) or an adapter to start from.
        """
        if self.mode not in MODES:
            raise ValueError(f"mode {self.mode!r} is not one of {list(MODES)}")
        for split in (self.train_split, self.eval_split):
            if split.startswith("test_") or not (MANIFESTS / f"{split}.json").exists():
                raise ValueError(f"{split!r} is a test split or has no manifest")
        if not isinstance(self.lr, float):
            raise ValueError(f"lr {self.lr!r} is not a float")
        counts = (self.max_length, self.epochs, self.evals_per_epoch, self.microbatch, self.grad_accum)
        if min(counts) < 1:
            raise ValueError(f"max_length, epochs, evals_per_epoch, microbatch, grad_accum must be positive: {counts}")
        entry = registry.load().get(self.parent)
        if entry is None or (entry.parent is not None and entry.adapter is None):
            raise ValueError(f"parent {self.parent!r} is not a registry entry with weights to start from")
        for h, w in self.exit_weights.items():
            if not (isinstance(h, int) and h > 0 and isinstance(w, int | float) and w >= 0):
                raise ValueError(f"exit_weights {h!r}: {w!r} needs a positive int exit and a non-negative weight")
