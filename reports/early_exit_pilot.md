# E pilot: the exit-loss weight (#71)

The two pilot configs of protocol.md (Selection rules, Extension), scored and chosen by its rule. Validation only.

## Setup

- Both start from C's adapter (`thinkguard-repro/thinkguard-repro-C@732211e`), train 1 epoch on the pilot split
  (1,000 rows: 31 optimizer steps of 32 rows and a last one of 8) with C's loss plus the exit-16 loss, and are
  scored once on the validation split (750 rows, decision-only, first-line `unsafe_f1`, as checkpoint selection).
- They differ only in the exit-16 weight: `configs/train/pilot_e_exit16_w1.yaml` (`{16: 1.0}`) and
  `pilot_e_exit16_w024.yaml` (`{16: 0.24}`, LayerSkip's weight for this layer).
- Colab L4, 2026-12-02, code `4a70ae2`, microbatch 1 with gradient accumulation 32 (protocol.md, Deviations).
- Exit agreement: `thinkguard.diagnose` on each checkpoint's own validation predictions, 2 rows per forward;
  `reports/exit_diagnostics.md` has every exit and segment. C's row is the baseline before any exit loss.

## Results

| | exit-16 weight | train run | validation `unsafe_f1` | within tolerance | exit-16 agreement, all (%) | tokens/step k=2 | tokens/step k=4 | peak memory |
|---|---|---|---|---|---|---|---|---|
| C | - | `20261112-2147-train-a88bcf0c` (checkpoint-1568) | 0.8924 | - | 3.6 | 1.00 | 1.00 | - |
| w1 | 1.0 | `20261202-0547-train-ad257944` | 0.8837 | yes | 51.7 | 2.30 | 3.08 | 18.0 GiB |
| w024 | 0.24 | `20261202-0615-train-7a7266db` | 0.8986 | yes | 45.5 | 2.12 | 2.60 | 18.0 GiB |

`unsafe_f1` is each run's `best_checkpoint.json`; agreement and tokens per full-model step are from the diagnose runs
`20261202-0528-diagnose-595171df` (C), `20261202-0608-diagnose-b10ed552` (w1) and
`20261202-0635-diagnose-80e4afd3` (w024). Peak memory is the line `thinkguard.train` prints at the end of a run.

## The rule, step by step

1. Quality tolerance: C's best validation `unsafe_f1` is 0.8924, so a pilot needs at least 0.8824. w1 (0.8837) and
   w024 (0.8986) are both within it.
2. Of those, the highest exit-16 agreement over all supervised validation positions: w1, 51.7% against 45.5%. No
   tie, so the tie rule (the lighter weight) does not apply.

Chosen: `exit_weights: {16: 1.0}`, for the full E run (#72) frozen in `configs/frozen/train_early_exit.yaml`.

## Notes

- w1 is within the tolerance by 0.13 points, far less than the sampling uncertainty of an F1 on 750 rows (on the
  order of 1 point). The full run trains much longer than 32 steps and may end on either side of it. If no E
  checkpoint is within the tolerance, E is reported as outside it, not replaced (protocol.md).
- Peak memory was measured on the L4 at microbatch 1. The full run on an A100 at microbatch 8 prints its own (#67).
- Exits 8 and 24 are diagnostics only: E trains and drafts from exit 16 alone.
- Agreement and tokens per step are replayed on stored outputs, not measured speedups (#70, #84).
- The same session's four failed runs (two diagnose and two training runs, out of memory or a dtype error before the
  fixes on this branch) scored nothing; they are listed in `reports/compute_ledger.csv`.
