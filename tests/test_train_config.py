"""thinkguard.training.config: the committed train configs load, L and C differ only in mode, bad values raise."""

import dataclasses

import pytest

from thinkguard import registry
from thinkguard.config import load
from thinkguard.paths import ROOT
from thinkguard.training.config import TrainConfig

TRAIN = ROOT / "configs/train"


@pytest.mark.parametrize("name", ["", "overfit_", "pilot_"])
def test_l_and_c_configs_differ_only_in_mode(name):
    l_config = dataclasses.asdict(load(TRAIN / f"{name}label_category.yaml", TrainConfig))
    c_config = dataclasses.asdict(load(TRAIN / f"{name}critique.yaml", TrainConfig))
    assert {k for k in l_config if l_config[k] != c_config[k]} == {"mode"}


@pytest.mark.parametrize(
    "change, match",
    [({"mode": "infer"}, "mode"), ({"eval_split": "test_wildguardtest"}, "test split"), ({"lr": "2e-4"}, "float"),
     ({"grad_accum": 0}, "positive"), ({"exit_weights": {0: 1.0}}, "exit_weights"),
     ({"exit_weights": {8: -1.0}}, "exit_weights"), ({"parent": "X"}, "parent"), ({"parent": "E-AR"}, "parent")],
)  # fmt: skip
def test_train_config_rejects(change, match, monkeypatch):
    untrained = {k: dataclasses.replace(e, adapter=None) for k, e in registry.load().items()}  # E-AR before #73
    monkeypatch.setattr(registry, "load", lambda: untrained)
    good = dataclasses.asdict(load(TRAIN / "critique.yaml", TrainConfig))
    with pytest.raises(ValueError, match=match):
        TrainConfig(**good | change)


@pytest.mark.parametrize("name, weight", [("w1", 1.0), ("w024", 0.24)])
def test_the_e_pilots_are_cs_pilot_from_c_with_exit_16(name, weight):
    c = dataclasses.asdict(load(TRAIN / "pilot_critique.yaml", TrainConfig))
    e = dataclasses.asdict(load(TRAIN / f"pilot_e_exit16_{name}.yaml", TrainConfig))
    assert {k for k in c if c[k] != e[k]} == {"parent", "exit_weights", "microbatch", "grad_accum"}
    assert (e["parent"], e["exit_weights"]) == ("C", {16: weight})
    assert e["microbatch"] * e["grad_accum"] == c["microbatch"] * c["grad_accum"]  # an L4's split of the same step


def test_the_frozen_e_config_is_c_for_one_epoch_from_c_with_the_pilots_weight():
    """E's full run (#72): the w1 pilot's exit weight (reports/early_exit_pilot.md), else C's training for 1 epoch."""
    c = dataclasses.asdict(load(TRAIN / "critique.yaml", TrainConfig))
    e = dataclasses.asdict(load(ROOT / "configs/frozen/train_early_exit.yaml", TrainConfig))
    assert {k: e[k] for k in c if c[k] != e[k]} == {"epochs": 1, "parent": "C", "exit_weights": {16: 1.0}}
