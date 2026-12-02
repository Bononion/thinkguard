"""Timing and memory of greedy and self-speculative decoding on one checkpoint (#82; protocol.md, Selection rules,
Extension: Timing): one raw record per request, aggregated later by report (#89).

Run from the repo root: python -m thinkguard.benchmark --config configs/decode/<x>.yaml [--adapter <checkpoint dir>]
Writes runs/<id>/manifest.json and runs/<id>/timing.jsonl (run). Stops before loading the model if a GPU already has
BUSY_MIB in use, and on a test split behind evaluate's firewall.
"""

import argparse
import contextlib
import json
import random
import subprocess
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch

from thinkguard import runs
from thinkguard.config import load
from thinkguard.data.manifest import load_split
from thinkguard.evaluate import MODES, check_firewall
from thinkguard.evaluation.generate import generate_batch
from thinkguard.models import checkpoint, load_condition
from thinkguard.prompts import encode

BUSY_MIB = 100  # protocol.md, Timing: a GPU with this much in use before the model loads is used by another process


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
    writes to path one JSON line per timed request, in the order run: {repeat, example_id, attention, draft_tokens,
    e2e_ms, model_ms, forwards_full, forwards_draft, prompt_tokens, tokens, score_path, allocated, peak_allocated,
    peak_reserved}. First the first config.warmup examples with every decoder, not written; then config.repeats
    blocks, each with every (example, decoder) once, shuffled by random.Random(config.seed).
    attention is the attention implementation transformers chose at load ("sdpa" unless it fell back to "eager").
    model_ms times model.generate; e2e_ms times encode through generate_batch (trim, unsafe score, decode). forwards_*
    count the forwards inside generate: greedy makes one per token at full depth; E-SSD one per verification at full
    depth and one per drafted token at the exit. The memory fields are torch.cuda's, in bytes: allocated before the
    request and the peaks during it (reset before it); None off CUDA.
    """
    cuda = model.device.type == "cuda"
    base = model.get_base_model() if hasattr(model, "get_base_model") else model  # the draft calls it too
    full, forwards, attention = base.config.num_hidden_layers, Counter(), base.config._attn_implementation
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
                    head = {"repeat": repeat, "example_id": example.example_id, "attention": attention}
                    f.write(json.dumps(head | record) + "\n")
                    f.flush()
    finally:
        handle.remove()


def gpu_memory_used():
    """MiB in use on each GPU from nvidia-smi, [] without one."""
    try:
        query = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        return [int(x) for x in subprocess.run(query, capture_output=True, text=True, check=True).stdout.split()]
    except (OSError, subprocess.CalledProcessError):
        return []


def main(argv=None):
    parser = argparse.ArgumentParser(description="Time greedy and self-speculative decoding of one checkpoint.")
    parser.add_argument("--config", required=True, help="a BenchmarkConfig YAML file")
    parser.add_argument("--adapter", type=Path, help="a checkpoint directory instead of the registry's adapter")
    args = parser.parse_args(argv)
    config = load(args.config, BenchmarkConfig)
    if args.adapter and config.split.startswith("test_"):  # a test split runs only registered, frozen checkpoints
        raise ValueError(f"{config.split}: --adapter is not allowed on a test split")
    entry = checkpoint(config.condition, args.adapter)
    check_firewall(args.config, config.split)
    used = gpu_memory_used()
    if any(mib >= BUSY_MIB for mib in used):  # before load_condition, so it is another process's memory
        raise ValueError(f"another process is using the GPU ({used} MiB in use): timings would be skewed")
    examples = load_split(config.split)
    parent = args.adapter and entry.adapter
    with runs.start_run("benchmark", config, splits=(config.split,), parent=parent) as run_dir:
        print(run_dir, flush=True)
        run(load_condition(entry), examples, config, run_dir / "timing.jsonl")


if __name__ == "__main__":
    main()
