# Selecting E (#73)

E's full run (#72), its validation-scored snapshots, and the checkpoint chosen by protocol.md's rule. Validation only.

## Setup

- `configs/frozen/train_early_exit.yaml`: C's adapter continued with C's loss plus the exit-16 loss at weight 1.0
  (`reports/early_exit_pilot.md`), 1 epoch on the train split (14,224 rows), 445 optimizer steps of microbatch 8 with
  gradient accumulation 4.
- Run `20261204-0802-train-38c886d2`, parent `C:thinkguard-repro/thinkguard-repro-C@732211e` (the manifest's).
- Scored on the validation split (750 rows, decision-only, first-line `unsafe_f1`) every 112 steps and at the last,
  as L and C (protocol.md, Checkpoint selection).
- GCP A100 40 GB (Spot), 2026-12-04, code `ab22379`; 68 minutes of training, peak memory 34.8 GiB.

## Snapshots

| checkpoint | epoch | validation `unsafe_f1` | within tolerance |
|---|---|---|---|
| checkpoint-112 | 0.25 | 0.8799 | no |
| checkpoint-224 | 0.50 | 0.8783 | no |
| checkpoint-336 | 0.76 | 0.8834 | yes |
| checkpoint-445 | 1.00 | 0.8859 | yes |

From the run's `trainer_state.json`; `best_checkpoint.json` names checkpoint-445.

## The rule, step by step

1. Checkpoint (protocol.md, Extension): as for L and C, the highest validation `unsafe_f1`, a tie going to the
   earlier step: checkpoint-445 (0.8859).
2. Quality tolerance: C's best validation `unsafe_f1` is 0.8924, so E needs at least 0.8824. checkpoint-445 is
   within it.

Chosen: checkpoint-445, frozen as `thinkguard-repro-E@77da4de` (adapter files only) in
`configs/frozen/source_manifest.json`; E-AR and E-SSD both load it (`configs/experiment_registry.yaml`).

## Exit 16 on the chosen checkpoint

Diagnose run `20261204-0942-diagnose-51387288`, on checkpoint-445's own validation predictions
(`reports/exit_diagnostics.md` has every segment):

| | exit-16 agreement, all (%) | accepted % k=2 | tokens/step k=2 | accepted % k=4 | tokens/step k=4 |
|---|---|---|---|---|---|
| C | 3.6 | 0.0 | 1.00 | 0.0 | 1.00 |
| E (checkpoint-445) | 79.4 | 94.6 | 2.86 | 95.6 | 4.77 |

## Notes

- checkpoint-445 is within the tolerance by 0.35 points, less than the sampling uncertainty of an F1 on 750 rows (on
  the order of 1 point).
- Agreement and acceptance do not enter the choice of checkpoint; they are replayed on stored outputs, not measured
  speedups (#70, #84).
- A first try, run `20261204-0748-train-38c886d2` (the same config), lost its Spot VM to preemption before its first
  scored step; it scored nothing and its directory went with the VM. The run above is the same config from step 0.
