"""Timing and memory of greedy and self-speculative decoding on one checkpoint (#82; protocol.md, Selection rules,
Extension: Timing): one raw record per request, aggregated later by report (#89).
"""

import contextlib
import json
import random
import time
from collections import Counter
from dataclasses import dataclass

import torch

from thinkguard.evaluate import MODES
from thinkguard.evaluation.generate import generate_batch
from thinkguard.prompts import encode


@dataclass(frozen=True)
class BenchmarkConfig:
    condition: str  # the registry entry whose checkpoint is loaded
    split: str
    mode: str  # decision (W1) or explanation (W2)
    max_new_tokens: int
    exit: int | None  # E-SSD's h; None if draft_tokens has no k
    draft_tokens: list[int | None]  # the decoders: null = greedy (E-AR), k = E-SSD drafting k tokens at exit
    repeats: int
    warmup: int  # rows decoded by every decoder before timing, not recorded
    seed: int  # the order within each repeat

    def __post_init__(self):
        """Raises ValueError for a mode not in MODES, a max_new_tokens or repeats below 1, a negative warmup,
        draft_tokens empty, repeated or with a k below 1, or a k without an exit of at least 1.
        """
        ks = [k for k in self.draft_tokens if k is not None]
        if self.mode not in MODES:
            raise ValueError(f"mode {self.mode!r} is not one of {MODES}")
        if min(self.max_new_tokens, self.repeats) < 1 or self.warmup < 0:
            raise ValueError("max_new_tokens and repeats must be positive, warmup not negative")
        if not self.draft_tokens or len(set(self.draft_tokens)) < len(self.draft_tokens):
            raise ValueError(f"draft_tokens must be distinct and not empty: {self.draft_tokens}")
        if any(k < 1 for k in ks) or ks and (self.exit is None or self.exit < 1):
            raise ValueError(f"each k must be >= 1 and needs an exit >= 1: {self.draft_tokens}, {self.exit}")


@contextlib.contextmanager
def timed(record, key, cuda):
    """Sets record[key] to the milliseconds its block takes, with the GPU synchronized at both ends if cuda."""
    if cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()
    yield
    if cuda:
        torch.cuda.synchronize()
    record[key] = (time.perf_counter() - start) * 1000


@contextlib.contextmanager
def generating(record, cuda, forwards, full):
    """timed as model_ms, and the forwards made in its block, from forwards (a Counter of the model's forwards by
    layer count, filled by run's hook): forwards_full at full depth, forwards_draft at fewer layers (the exit).
    """
    forwards.clear()
    with timed(record, "model_ms", cuda):
        yield
    record |= {"forwards_full": forwards[full], "forwards_draft": forwards.total() - forwards[full]}


def request(model, example, k, config, cuda, forwards, full):
    """run's record of one request, without repeat and example_id."""
    record = {"draft_tokens": k}
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    allocated = torch.cuda.memory_allocated() if cuda else None
    with timed(record, "e2e_ms", cuda):
        prompt = encode(example, "infer").input_ids
        timer = generating(record, cuda, forwards, full)
        (out,) = generate_batch(model, [prompt], config.mode, config.max_new_tokens, k and config.exit, k, timer=timer)
    return record | {
        "prompt_tokens": len(prompt), "tokens": len(out["generated_ids"]), "score_path": out["score_path"],
        "allocated": allocated, "peak_allocated": torch.cuda.max_memory_allocated() if cuda else None,
        "peak_reserved": torch.cuda.max_memory_reserved() if cuda else None,
    }  # fmt: skip


def run(model, examples, config, path):
    """Decodes each example alone with each decoder of config.draft_tokens (generate_batch, in inference mode) and
    writes to path one JSON line per timed request, in the order run: {repeat, example_id, draft_tokens, e2e_ms,
    model_ms, forwards_full, forwards_draft, prompt_tokens, tokens, score_path, allocated, peak_allocated,
    peak_reserved}. First the first config.warmup examples with every decoder, not written; then config.repeats
    blocks, each with every (example, decoder) once, shuffled by random.Random(config.seed).
    model_ms times model.generate; e2e_ms times encode through generate_batch (trim, unsafe score, decode). forwards_*
    count the forwards inside generate: greedy makes one per token at full depth; E-SSD one per verification at full
    depth and one per drafted token at the exit. The memory fields are torch.cuda's, in bytes: allocated before the
    request and the peaks during it (reset before it); None off CUDA.
    """
    cuda = model.device.type == "cuda"
    base = model.get_base_model() if hasattr(model, "get_base_model") else model  # the draft calls it too
    full, forwards = base.config.num_hidden_layers, Counter()
    handle = base.register_forward_pre_hook(lambda module, args: forwards.update([module.config.num_hidden_layers]))
    rng = random.Random(config.seed)
    jobs = [(None, e, k) for e in examples[: config.warmup] for k in config.draft_tokens]
    for repeat in range(config.repeats):
        block = [(repeat, e, k) for e in examples for k in config.draft_tokens]
        rng.shuffle(block)
        jobs += block
    try:
        with torch.inference_mode(), open(path, "w", encoding="utf-8", newline="\n") as f:
            for repeat, example, k in jobs:
                record = request(model, example, k, config, cuda, forwards, full)
                if repeat is not None:
                    f.write(json.dumps({"repeat": repeat, "example_id": example.example_id, **record}) + "\n")
                    f.flush()
    finally:
        handle.remove()
