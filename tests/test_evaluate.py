"""thinkguard.evaluate: config checks, and the test-set firewall on a throwaway git repo in tmp_path."""

import dataclasses
import subprocess

import pytest

from thinkguard import evaluate, registry, runs
from thinkguard.config import load
from thinkguard.data.sources import TEST_SETS
from thinkguard.evaluate import EvalConfig, check_firewall
from thinkguard.paths import ROOT


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True,
                   capture_output=True)  # fmt: skip


@pytest.fixture
def frozen(tmp_path):
    """A repo whose frozen/ has ok.yaml (committed), edited.yaml (committed, then changed), new.yaml (never added) and
    ignored.yaml (ignored, so git status prints nothing for it); outside.yaml sits next to frozen/.
    """
    d = tmp_path / "frozen"
    d.mkdir()
    git(tmp_path, "init", "-q")
    for name in ("ok.yaml", "edited.yaml"):
        (d / name).write_text("a: 1\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "freeze")
    (d / "edited.yaml").write_text("a: 2\n")
    (tmp_path / ".git/info/exclude").write_text("frozen/ignored.yaml\n")
    for path in (d / "new.yaml", d / "ignored.yaml", tmp_path / "outside.yaml"):
        path.write_text("a: 1\n")
    return d


@pytest.mark.parametrize(
    "name, match",
    [("../outside.yaml", "needs a config under"), ("new.yaml", "not committed"), ("ignored.yaml", "not committed"),
     ("edited.yaml", "not committed")],
)  # fmt: skip
def test_firewall_blocks_a_test_split_without_a_committed_frozen_config(frozen, name, match):
    with pytest.raises(ValueError, match=match):
        check_firewall(frozen / name, "test_wildguardtest", frozen)


def test_firewall_lets_a_committed_frozen_config_and_other_splits_through(frozen, monkeypatch):
    monkeypatch.setattr(runs, "dirty", lambda: False)
    check_firewall(frozen / "ok.yaml", "test_wildguardtest", frozen)
    check_firewall(frozen.parent / "outside.yaml", "smoke", frozen)


def test_firewall_blocks_a_test_split_on_uncommitted_code(frozen, monkeypatch):
    monkeypatch.setattr(runs, "dirty", lambda: True)
    with pytest.raises(ValueError, match="needs committed code"):
        check_firewall(frozen / "ok.yaml", "test_wildguardtest", frozen)
    check_firewall(frozen / "ok.yaml", "smoke", frozen)  # only test splits


def test_evaluate_exits_on_a_test_split_before_reading_data(tmp_path, monkeypatch):
    config = tmp_path / "x.yaml"
    config.write_text("condition: R\nsplit: test_wildguardtest\nmode: decision\nmax_new_tokens: 8\nbatch_size: 4\n")
    monkeypatch.setattr(evaluate, "load_split", lambda name: pytest.fail("read the split before the firewall"))
    with pytest.raises(ValueError, match="needs a config under"):
        evaluate.main(["--config", str(config)])


def test_evaluate_refuses_an_adapter_on_a_test_split(tmp_path):
    config = tmp_path / "x.yaml"
    config.write_text("condition: C\nsplit: test_wildguardtest\nmode: decision\nmax_new_tokens: 8\nbatch_size: 4\n")
    with pytest.raises(ValueError, match="--adapter is not allowed"):
        evaluate.main(["--config", str(config), "--adapter", str(tmp_path)])


def test_evaluate_refuses_a_trained_condition_without_an_adapter(tmp_path, monkeypatch):
    config = tmp_path / "x.yaml"
    config.write_text("condition: C\nsplit: smoke\nmode: decision\nmax_new_tokens: 8\nbatch_size: 4\n")
    monkeypatch.setattr(evaluate, "load_split", lambda name: pytest.fail("read the split before the adapter check"))
    untrained = {k: dataclasses.replace(e, adapter=None) for k, e in registry.load().items()}  # C before #63
    monkeypatch.setattr(registry, "load", lambda: untrained)
    with pytest.raises(ValueError, match="C has no adapter"):
        evaluate.main(["--config", str(config)])


GOOD = {"condition": "R", "split": "smoke", "mode": "decision", "max_new_tokens": 32, "batch_size": 16}


@pytest.mark.parametrize(
    "field, value, match",
    [("condition", "X", "condition 'X'"), ("split", "nope", "split 'nope'"), ("mode", "fast", "mode 'fast'"),
     ("max_new_tokens", 0, "must be positive"), ("batch_size", -1, "must be positive"),
     ("exit", 8, "R decodes greedily"), ("draft_tokens", 4, "R decodes greedily")],
)  # fmt: skip
def test_config_rejects_bad_values(field, value, match):
    EvalConfig(**GOOD)
    with pytest.raises(ValueError, match=match):
        EvalConfig(**GOOD | {field: value})


SSD = GOOD | {"condition": "E-SSD", "batch_size": 1, "exit": 8, "draft_tokens": 4}


@pytest.mark.parametrize("field, value", [("exit", None), ("draft_tokens", None), ("exit", 0), ("batch_size", 2)])
def test_a_self_speculative_config_needs_exit_draft_tokens_and_batch_size_1(field, value):
    EvalConfig(**SSD)
    with pytest.raises(ValueError, match="E-SSD decodes self-speculatively"):
        EvalConfig(**SSD | {field: value})


@pytest.mark.parametrize("split", TEST_SETS)
def test_frozen_test_configs_differ_from_rs_only_in_condition(split):
    """B, L, C and E-AR run on each test set with the settings R passed the harness gate with (protocol.md, Harness
    gate; Extension: E on the test sets).
    """
    conditions = ("R", "B", "L", "C", "E-AR")
    configs = {c: dataclasses.asdict(load(ROOT / f"configs/frozen/{c}_test_{split}.yaml", EvalConfig)) for c in "RBLC"}
    configs["E-AR"] = dataclasses.asdict(load(ROOT / f"configs/frozen/E-AR_test_{split}.yaml", EvalConfig))
    for c in conditions[1:]:
        assert {k for k in configs[c] if configs[c][k] != configs["R"][k]} == {"condition"}


EVAL_CONFIGS = sorted([*(ROOT / "configs/eval").glob("*.yaml"), *(ROOT / "configs/frozen").glob("*_test_*.yaml")])


@pytest.mark.parametrize("path", EVAL_CONFIGS, ids=lambda p: p.name)
def test_every_committed_eval_config_loads(path):
    load(path, EvalConfig)  # raises on an unknown key, condition or split, or E-SSD without exit and k
