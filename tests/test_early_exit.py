"""thinkguard.training.early_exit on the tiny model (conftest.py, 2 layers), on CPU in float32."""

import dataclasses

import pytest

torch = pytest.importorskip("torch")

import torch.nn.functional as F  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from test_train import CONFIG, CPU, synthetic_rows  # noqa: E402

from thinkguard.models import load  # noqa: E402
from thinkguard.models.exits import exit_logits  # noqa: E402
from thinkguard.train import make_trainer  # noqa: E402
from thinkguard.training.data import IGNORE, collate  # noqa: E402
from thinkguard.training.early_exit import early_exit_loss  # noqa: E402


@pytest.fixture
def lora(tiny_model):
    config = LoraConfig(r=4, target_modules=["q_proj", "v_proj"], init_lora_weights=False)
    return get_peft_model(load(tiny_model, device="cpu", dtype=torch.float32), config)


def test_zero_weights_give_c_loss_and_weights_normalize(lora):
    batch = collate(synthetic_rows())
    with torch.no_grad():
        out = lora(**batch, output_hidden_states=True)
        loss, parts = early_exit_loss(lora, batch, {1: 0.0})
        assert torch.equal(loss, out.loss) and torch.equal(parts["loss_final"], out.loss)
        logits = exit_logits(lora, out.hidden_states, 1)[:, :-1].flatten(0, 1)  # every position, then masked
        exit_1 = F.cross_entropy(logits, batch["labels"][:, 1:].flatten(), ignore_index=IGNORE)
        expected = (out.loss + 3 * exit_1) / 4
        loss, parts = early_exit_loss(lora, batch, {1: 3.0})
        assert torch.allclose(loss, expected, atol=1e-6) and torch.allclose(parts["loss_exit_1"], exit_1, atol=1e-6)


def test_the_trainer_uses_the_early_exit_loss_only_with_exit_weights(lora, tmp_path):
    batch = collate(synthetic_rows())
    config = dataclasses.replace(CONFIG, exit_weights={1: 3.0})
    trainer = make_trainer(lora, config, synthetic_rows(), tmp_path, **CPU)
    plain = make_trainer(lora, CONFIG, synthetic_rows(), tmp_path, **CPU)
    with torch.no_grad():
        assert torch.allclose(trainer.compute_loss(lora, batch), early_exit_loss(lora, batch, {1: 3.0})[0])
        assert torch.equal(plain.compute_loss(lora, batch), lora(**batch).loss)


def test_e_trains_from_a_saved_adapter_and_its_saved_adapter_keeps_every_exit(tiny_model, tmp_path):
    """E's path (#69): C's saved adapter loaded trainable, 2 steps of the early-exit loss, saved and reloaded. Only
    LoRA weights change, C's file is untouched, each step logs the loss parts that make up its loss, and the reload
    gives the same logits at every exit.
    """
    torch.manual_seed(1)
    lora = LoraConfig(r=4, target_modules=["q_proj", "v_proj"], init_lora_weights=False)
    get_peft_model(load(tiny_model, device="cpu", dtype=torch.float32), lora).save_pretrained(tmp_path / "C")
    c_file = (tmp_path / "C/adapter_model.safetensors").read_bytes()
    model = load(tiny_model, adapter=tmp_path / "C", device="cpu", dtype=torch.float32, trainable=True)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    config = dataclasses.replace(CONFIG, exit_weights={1: 1.0}, microbatch=2, grad_accum=2)
    trainer = make_trainer(model, config, synthetic_rows(), tmp_path / "run", **CPU, max_steps=2)
    trainer.train()
    logs = [h for h in trainer.state.log_history if "loss" in h]
    assert len(logs) == 2 and all(h["loss"] == pytest.approx((h["loss_final"] + h["loss_exit_1"]) / 2, abs=1e-3)
                                  for h in logs)  # fmt: skip
    changed = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    assert changed and all("lora_" in n for n in changed)
    assert (tmp_path / "C/adapter_model.safetensors").read_bytes() == c_file

    model.eval().save_pretrained(tmp_path / "E")
    reloaded = load(tiny_model, adapter=tmp_path / "E", device="cpu", dtype=torch.float32)
    ids = collate(synthetic_rows())["input_ids"]
    with torch.no_grad():
        trained, loaded = (m(ids, output_hidden_states=True).hidden_states for m in (model, reloaded))
        for h in (1, 2):
            assert torch.equal(exit_logits(model, trained, h), exit_logits(reloaded, loaded, h))
