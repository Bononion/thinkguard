"""thinkguard.models.load on the tiny model (conftest.py), on CPU in float32."""

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

from thinkguard.models import load

IDS = torch.tensor([[128000, 20451, 6220, 128009]])


def logits(model):
    with torch.no_grad():
        return model(IDS).logits


def test_load_gives_the_base_and_attaches_an_adapter(tiny_model, tmp_path):
    base = AutoModelForCausalLM.from_pretrained(tiny_model, dtype=torch.float32)
    torch.manual_seed(1)  # init_lora_weights=False: B is random, not 0, so the adapter changes the logits
    lora = LoraConfig(r=4, target_modules=["q_proj", "v_proj"], init_lora_weights=False)
    with_lora = get_peft_model(base, lora)
    expected = logits(with_lora)
    with_lora.save_pretrained(tmp_path / "adapter")

    plain = load(tiny_model, device="cpu", dtype=torch.float32)
    assert not plain.training
    with torch.no_grad(), with_lora.disable_adapter():
        assert torch.equal(logits(plain), logits(with_lora))
    adapted = load(tiny_model, adapter=tmp_path / "adapter", device="cpu", dtype=torch.float32)
    assert torch.equal(logits(adapted), expected)
    assert not torch.allclose(logits(adapted), logits(plain))


def test_load_condition_takes_a_registered_adapter_from_the_hub_and_a_directory_as_is(tmp_path, monkeypatch):
    from thinkguard import models
    from thinkguard.registry import Entry

    calls = []
    monkeypatch.setattr(models, "hub", lambda name: (f"org/{name}", f"rev-{name}"))
    monkeypatch.setattr(models, "load", lambda *args, **kwargs: calls.append((args, kwargs)))
    for adapter in ("thinkguard-repro-C", str(tmp_path)):
        models.load_condition(Entry("C", "r", "base", "B", adapter, "greedy"), device="cpu")
    assert calls == [
        (("org/base", "rev-base"), {"adapter": "org/thinkguard-repro-C", "adapter_revision": "rev-thinkguard-repro-C",
                                    "device": "cpu", "trainable": False}),
        (("org/base", "rev-base"), {"adapter": str(tmp_path), "adapter_revision": None, "device": "cpu",
                                    "trainable": False}),
    ]  # fmt: skip


def test_an_adapter_loads_trainable_only_when_asked(tiny_model, tmp_path):
    torch.manual_seed(1)
    lora = LoraConfig(r=4, target_modules=["q_proj", "v_proj"], init_lora_weights=False)
    get_peft_model(AutoModelForCausalLM.from_pretrained(tiny_model, dtype=torch.float32), lora).save_pretrained(
        tmp_path
    )
    frozen = load(tiny_model, adapter=tmp_path, device="cpu", dtype=torch.float32)
    trainable = load(tiny_model, adapter=tmp_path, device="cpu", dtype=torch.float32, trainable=True)
    assert not any(p.requires_grad for p in frozen.parameters())
    assert all(p.requires_grad == ("lora_" in n) for n, p in trainable.named_parameters())
    assert torch.equal(logits(frozen), logits(trainable))
