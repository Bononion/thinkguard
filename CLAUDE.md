# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A reproduction of ThinkGuard (critique-augmented safety guard on Llama Guard 3-8B, LoRA instead of the paper's full
fine-tuning), extended with LayerSkip-style early exit and self-speculative decoding. Work is tracked as GitHub issues
`[P<phase>-<nn>]` (phases P1–P9); each issue has Tasks, Acceptance criteria and **Depends on**. Check the issue before
starting work on it.

Conditions (defined in #27): B = Llama Guard 3-8B; L = B + `label_category` LoRA (keeps categories, drops only the
critique; always named `label_category` in code); C = B + critique LoRA; R = released ThinkGuard (reference);
E-AR / E-SSD = C after early-exit adaptation, decoded greedy vs self-speculative. E-AR and E-SSD are ONE checkpoint,
two decoding modes.

Implemented: `thinkguard.data`, `thinkguard.prompts` (the prompt contract: `serialize`, `encode`), the paper's
BeaverTails scoring (`evaluation/paper.py`), config loading, the experiment registry and run manifests, model loading
(`models`, early-exit logits in `models/exits.py`), and the evaluate command (`thinkguard.evaluate`: batched greedy
generation, E-SSD's self-speculative decoding (transformers' `assistant_early_exit`, batch size 1) and the unsafe
score in `evaluation/generate.py`, `evaluation/score.py`), and `results/scores.csv` from stored predictions
(`thinkguard.report`, needs no torch), and training L and C (`thinkguard.train`: B + LoRA with Hugging Face's
Trainer, rows and masks in `training/data.py`, validation scoring through the evaluate path).

## Commands

Setup is Linux + NVIDIA GPU (`bash scripts/setup_env.sh`, needs `HF_HOME`, `CKPT_DIR`, and `HF_TOKEN` for the gated
Llama Guard / WildGuardTest). The data code and tests run anywhere after `uv sync --group gpu` (CPU torch is enough).
Run everything through `uv run`; never `pip install` into `.venv`. Add or change a dependency with `uv add` so
`uv.lock` stays in sync.

```bash
uv sync --group gpu                          # .venv from uv.lock; torch is needed by the tests too
uv run ruff check                            # line length 120, py311
uv run ruff format --check
uv run pytest -m "not gpu"                   # what CI runs; `gpu` marker = needs CUDA
uv run pytest tests/test_manifest.py::test_written_manifest_loads_and_an_edited_id_raises
uv run python -m thinkguard.evaluate --config configs/eval/smoke_R.yaml [--resume runs/<id>]   # GPU host
uv run python -m thinkguard.report scores --runs <id> [<id> ...]   # → results/scores.csv, no GPU
uv run python -m thinkguard.report gate     # results/scores.csv → results/gate.md (R vs paper, #13)
uv run python -m thinkguard.report reproduction   # → results/table_reproduction.md (questions 1-3, #19)
uv run python -m thinkguard.report categories     # → results/table_categories.md (BeaverTails categories, #19)
uv run python -m thinkguard.report adaptation     # → results/table_adaptation.md (C vs E-AR, E-SSD, #85)
uv run python -m thinkguard.report all            # every results/*.md built from results/*.csv (#93)
uv run python -m thinkguard.train --config configs/train/critique.yaml [--resume <run dir>]   # GPU host
uv run python -m thinkguard.diagnose --condition C --predictions <validation predictions> --exits 8 16 24   # GPU host
uv run python -m thinkguard.report exits --runs <diagnose id> [...]   # → reports/exit_diagnostics.md, no GPU
uv run python -m thinkguard.trace --ar <E-AR run> --ssd <E-SSD run>   # GPU host if a row differs
uv run python -m thinkguard.report correctness --runs <trace id> [...]   # → reports/decoder_correctness.md
uv run python -m thinkguard.benchmark --config configs/decode/<x>.yaml [--adapter <ckpt>]   # GPU host, timing.jsonl
uv run python -m thinkguard.report performance --runs <benchmark id> [...]   # → results/table_performance.md (#89)
```

The evaluate command reads its split's source from `data/interim/` (not in git), so run steps 1–2 of the data
pipeline below first on a fresh host (Colab). Set `THINKGUARD_RUNS` to persistent storage so runs survive a disconnect.

Data pipeline, run from the repo root in this order (each module's docstring says what it reads and writes):

1. `uv run python -m thinkguard.data.normalize` → `data/interim/<source>.jsonl` (not in git)
2. `uv run python -m thinkguard.data.filter_train` → `data/interim/critique_filtered.jsonl`,
   `reports/label_conflicts.jsonl`
3. `uv run python -m thinkguard.data.manifest` → `data/manifests/<split>.json` (in git)
4. `uv run python -m thinkguard.data.token_lengths` → `reports/token_length_report.csv` (evidence for `max_length`)

## Architecture and invariants

- **Sources** are pinned in `configs/data/sources.yaml` (url with `{revision}`, expected `rows` / `unsafe_rows`).
  `sources.load` reads them via `datasets.load_dataset` and raises if the counts differ. Never load a source another
  way. `configs/frozen/source_manifest.json` pins the papers and repos used.
- **`Example`** (`data/schema.py`) is the one record format for every source. Model inputs keep raw text;
  `prompt_hash` / `pair_hash` (`data/keys.py`, NFC + whitespace-collapsed) are only match keys.
- **Labels:** `teacher_*` comes from the critique, `gold_*` from human annotations (critique rows get gold from
  `beavertails_30k_train`). One is never filled from the other. Training uses the teacher label.
- **Rules live in `protocol.md`, code applies them.** Filtering (first matching `exclusion_reason` wins) and the
  grouped validation split (by `prompt_hash`, seed rule) are specified there; change the protocol first, then the code.
- **Splits are loaded only through `thinkguard.data.manifest.load_split(name)`**, which checks the sha256 of the
  rows' content (not just the ids). The four test sets are `sources.TEST_SETS`.
- **Determinism:** generated files have no timestamps, use `newline="\n"`, and a rerun must be byte-identical.
- **Test-set firewall (#9, protocol.md):** `thinkguard.evaluate` runs a `test_*` split only from a committed,
  unchanged config under `configs/frozen/` and committed code.
- Tests use tiny inline fixtures and `tmp_path`; a test that hits the network is skipped when `CI=true`. The one
  exception is the tokenizer: B's is gated, so `tests/conftest.py` sets `THINKGUARD_TOKENIZER=thinkguard-released`
  (unless already set), which loads R's public one: it gives B's ids and offsets on every train and test row (checked
  once, in the commit that set it up).

## Conventions

- Docstrings state exactly what a function returns or raises; module docstrings start with what it does, then
  "Run from the repo root: python -m ..." and what it writes. Match that style.
- Commits: one concrete, reviewable step each (aim for < 100 changed lines), short imperative title. A commit doesn't
  need its own issue; add `Closes #N` / `Part of #N` to the body when it belongs to one.
- Branches: `p<phase>-<topic>`, or `refactor/<topic>` for cleanup. Only `Closes #N` lines in a PR body close issues.
