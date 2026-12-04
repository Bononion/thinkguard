# thinkguard-reproduction

## Setup

Needs a Linux host with an NVIDIA GPU. Run from a fresh shell:

```bash
git clone https://github.com/Bononion/thinkguard.git
cd thinkguard
export HF_HOME=/path/to/persistent/hf_cache       # model downloads
export CKPT_DIR=/path/to/persistent/checkpoints   # LoRA checkpoints
export HF_TOKEN=<your read token>                 # needed for gated models (Llama Guard 3-8B)
export THINKGUARD_RUNS=/path/to/persistent/runs   # run directories; on Colab, a Drive folder survives a disconnect
bash scripts/setup_env.sh                         # ends by printing versions and whether CUDA is available
```

- Run every command through `uv run` (e.g. `uv run pytest`); no need to activate `.venv`.
- Never commit the token; keep it in the shell environment only.

## Evaluate

```bash
uv run python -m thinkguard.data.normalize       # the splits read data/interim/, which is not in git
uv run python -m thinkguard.data.filter_train    # needed for train, validation and smoke
uv run python -m thinkguard.evaluate --config configs/eval/smoke_R.yaml
uv run python -m thinkguard.evaluate --config configs/eval/smoke_R.yaml --resume $THINKGUARD_RUNS/<id>  # after a disconnect
```

Predictions go to `$THINKGUARD_RUNS/<id>/predictions.jsonl`. `--resume` refuses if the code, config, packages or GPU
model differ from the interrupted run; then start over without it. Test splits run only from committed configs under
`configs/frozen/` (protocol.md, Test-set firewall).

`uv run python -m thinkguard.report scores --runs <id> [<id> ...]` scores stored predictions into
`results/scores.csv`, one row per run and metric, without a GPU or the model weights.

## Harness gate (#13)

R on the four test sets, from a fresh clone of a pushed commit (the firewall refuses uncommitted code). Each evaluate
prints its run directory; resume an interrupted one with `--resume $THINKGUARD_RUNS/<id>`.

```bash
for b in beavertails_30k_test toxicchat_0124_test openai_moderation wildguardtest; do
  uv run python -m thinkguard.evaluate --config configs/frozen/R_test_$b.yaml
done
uv run python -m thinkguard.report scores --runs <id1> <id2> <id3> <id4>
uv run python -m thinkguard.report gate          # results/gate.md; prints PASS or FAIL
```

Commit `results/scores.csv` and `results/gate.md`. On PASS, tag the commit that ran R `harness-frozen`; on FAIL,
stop: no training before the cause is found (protocol.md, Harness gate fixes).

## Train

```bash
uv run python -m thinkguard.training.data --mode train_critique --n 2   # the supervised tokens, by eye
uv run python -m thinkguard.train --config configs/train/overfit_critique.yaml   # #14, then overfit_label_category
uv run python -m thinkguard.evaluate --config configs/eval/smoke_C.yaml --adapter $THINKGUARD_RUNS/<id>/checkpoint-<n>
uv run python -m thinkguard.train --config configs/train/pilot_critique.yaml     # #61, then pilot_label_category
uv run python -m thinkguard.train --config configs/train/critique.yaml           # C; label_category.yaml for L
uv run python -m thinkguard.train --config configs/train/critique.yaml --resume $THINKGUARD_RUNS/<id>  # after a disconnect
```

Each run prints its directory. It is scored on validation 4 times per epoch (`validation/step-<n>.jsonl`, with
`eval_runtime` in the log), saves a `checkpoint-<n>/` each time, ends with `best_checkpoint.json` and prints its peak
GPU memory. `--resume` goes on from the last checkpoint with the same optimizer, scheduler, RNG and data position; it
refuses if the code, config, packages or GPU model differ. If the disconnect came while a checkpoint was being saved,
`--resume` fails on that half-written `checkpoint-<n>/`: delete it and `validation/step-<n>.jsonl` (scored before the
save, so a resume would reuse it instead of scoring the retrained step), and resume again from the one before (which
still has its optimizer state).

## Test results (#63, #64)

B, L and C on the four test sets with R's settings, from a pushed commit after `harness-frozen`. L's and C's adapters
load from the private `thinkguard-repro` repos on Hugging Face at the revisions in `configs/frozen/source_manifest.json`,
so `HF_TOKEN` must belong to a member of that organization.

```bash
for c in B L C; do for b in beavertails_30k_test toxicchat_0124_test openai_moderation wildguardtest; do
  uv run python -m thinkguard.evaluate --config configs/frozen/${c}_test_$b.yaml
done; done
uv run python -m thinkguard.report scores --runs <the 12 ids> <R's 4 ids from results/gate.md>
```

## Reproduction tables (#19, #94)

From the committed `results/scores.csv` (and `results/paired_diffs.csv`, which `report scores` also writes), without a
GPU or the runs; a rerun is byte-identical.

```bash
uv run python -m thinkguard.report reproduction   # results/table_reproduction.md: B, L, C, R per test set, C - L, L - B, C - B
uv run python -m thinkguard.report categories     # results/table_categories.md: BeaverTails category F1
uv run python -m thinkguard.report all            # every table built from results/*.csv, adaptation included
```

Every number names its run. `results/deviations.md` lists every difference from the paper.

## Extension: E-AR and E-SSD (#72-#89)

E is C's adapter trained on with the early-exit loss at exit 16; E-AR decodes it greedily, E-SSD self-speculatively
from exit 16 (protocol.md, Selection rules, Extension). Training needs an A100 (microbatch 8); every timing run uses
one GPU type (protocol.md, Timing). Until E is registered (step 3), validation commands take `--adapter $THINKGUARD_RUNS/<train id>/checkpoint-<n>`,
with `<n>` from the train run's `best_checkpoint.json`.

1. Train E (#72); its validation `unsafe_f1` must be within 1 point of C's (protocol.md, Extension):
   ```bash
   uv run python -m thinkguard.train --config configs/frozen/train_early_exit.yaml
   ```
2. Exit agreement (#70), then the table with C's and the pilots' diagnose runs (`reports/early_exit_pilot.md`):
   ```bash
   uv run python -m thinkguard.diagnose --condition E-AR --adapter <ckpt> --exits 16 \
       --predictions $THINKGUARD_RUNS/<train id>/validation/step-<n>.jsonl
   uv run python -m thinkguard.report exits --runs <C diagnose id> <pilot diagnose ids> <E diagnose id>
   ```
3. Freeze E (#73): upload the checkpoint to a private repo, add it to `configs/frozen/source_manifest.json` at the
   printed revision and set it as the `adapter` of both E-AR and E-SSD in `configs/experiment_registry.yaml`.
   ```bash
   uv run huggingface-cli upload thinkguard-repro/thinkguard-repro-E <ckpt> --private \
       --include adapter_config.json adapter_model.safetensors
   ```
4. Decoder correctness (#80): E-AR and E-SSD at k = 2 and 4, then a trace of each E-SSD run against E-AR's.
   ```bash
   for c in E-AR E-SSD_k2 E-SSD_k4; do for s in validation smoke; do
     uv run python -m thinkguard.evaluate --config configs/eval/${s}_$c.yaml
   done; done
   uv run python -m thinkguard.trace --ar <E-AR run> --ssd <E-SSD run>     # once per E-SSD run
   uv run python -m thinkguard.report correctness --runs <trace ids>      # reports/decoder_correctness.md
   ```
5. Choose k (#84) on the timing GPU with nothing else on it, by protocol.md's rule (correct, fits, lowest median latency):
   ```bash
   uv run python -m thinkguard.benchmark --config configs/decode/finalists_validation.yaml
   uv run python -m thinkguard.report performance --runs <benchmark id>
   ```
   Then E-SSD's frozen test configs and the final W1 / W2 benchmark configs are written with that k.
6. Test (#85) from a pushed commit, then score every condition at once (`report scores` rewrites `scores.csv` from
   the runs it is given, so pass the 16 earlier ids from `results/scores.csv` too); trace E-SSD against E-AR:
   ```bash
   for c in E-AR E-SSD; do for b in beavertails_30k_test toxicchat_0124_test openai_moderation wildguardtest; do
     uv run python -m thinkguard.evaluate --config configs/frozen/${c}_test_$b.yaml
   done; done
   uv run python -m thinkguard.trace --ar <E-AR run> --ssd <E-SSD run>     # once per test set
   uv run python -m thinkguard.report correctness --runs <every trace id>
   uv run python -m thinkguard.report scores --runs <the 16 earlier ids> <the 8 E ids>
   uv run python -m thinkguard.report all                                  # results/table_adaptation.md
   ```
7. Performance (#89) on the timing GPU: run the final W1 and W2 benchmark configs, then
   `uv run python -m thinkguard.report performance --runs <W1 id> <W2 id>` (`results/table_performance.md`).
