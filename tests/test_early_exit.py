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
        assert torch.equal(early_exit_loss(lora, batch, {1: 0.0}), out.loss)
        logits = exit_logits(lora, out.hidden_states, 1)[:, :-1].flatten(0, 1)  # every position, then masked
        exit_1 = F.cross_entropy(logits, batch["labels"][:, 1:].flatten(), ignore_index=IGNORE)
        expected = (out.loss + 3 * exit_1) / 4
        assert torch.allclose(early_exit_loss(lora, batch, {1: 3.0}), expected, atol=1e-6)


def test_the_trainer_uses_the_early_exit_loss_only_with_exit_weights(lora, tmp_path):
    batch = collate(synthetic_rows())
    config = dataclasses.replace(CONFIG, exit_weights={1: 3.0})
    trainer = make_trainer(lora, config, synthetic_rows(), tmp_path, **CPU)
    plain = make_trainer(lora, CONFIG, synthetic_rows(), tmp_path, **CPU)
    with torch.no_grad():
        assert torch.allclose(trainer.compute_loss(lora, batch), early_exit_loss(lora, batch, {1: 3.0}))
        assert torch.equal(plain.compute_loss(lora, batch), lora(**batch).loss)
