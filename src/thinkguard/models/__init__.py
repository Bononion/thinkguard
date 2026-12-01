"""Load a model for one condition of configs/experiment_registry.yaml: its base, plus its LoRA adapter if it has one."""

from dataclasses import replace
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from thinkguard import registry
from thinkguard.registry import hub


def load(
    path, revision=None, adapter=None, adapter_revision=None, device="cuda", dtype=torch.bfloat16, trainable=False
):
    """The causal LM at path (a Hugging Face repo id or a local directory) and revision, with the PEFT adapter at
    adapter (the same kinds) and adapter_revision on top if given (its weights trainable if trainable), in eval mode,
    on device, in dtype.
    """
    model = AutoModelForCausalLM.from_pretrained(path, revision=revision, dtype=dtype, device_map=device)
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter, revision=adapter_revision, is_trainable=trainable)
    return model.eval()


def load_condition(entry, device="cuda", trainable=False):
    """load for a registry entry: its base at the revision pinned in the source manifest, and its adapter: a local
    checkpoint directory (evaluate --adapter), or else a model in the source manifest at its pinned revision.
    """
    adapter = revision = None
    if entry.adapter is not None:
        adapter, revision = (entry.adapter, None) if Path(entry.adapter).is_dir() else hub(entry.adapter)
    return load(*hub(entry.base), adapter=adapter, adapter_revision=revision, device=device, trainable=trainable)


def checkpoint(condition, adapter=None):
    """condition's registry entry, with adapter (a checkpoint directory, made absolute) in place of its own if given.
    Raises ValueError if the entry is trained from a parent and has no adapter either way: it would load its parent.
    """
    entry = registry.load()[condition]
    if adapter is not None:
        return replace(entry, adapter=str(Path(adapter).resolve()))
    if entry.parent is not None and entry.adapter is None:
        raise ValueError(f"{condition} has no adapter in the registry: pass --adapter <checkpoint dir>")
    return entry
