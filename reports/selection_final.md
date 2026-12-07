# Selecting the draft length k (#84)

E-SSD's draft length on E, chosen by protocol.md's rule (Selection rules, Extension: Draft length k). Validation only.

## Setup

- E: `thinkguard-repro-E@77da4de` (`reports/early_exit_selection.md`), exit `h` = 16; E-AR and E-SSD load it.
- Candidates: k = 2 and k = 4.
- GCP A100-SXM4-40GB, driver 580.178.04, sdpa, torch 2.8.0, transformers 4.57.1, code `d467034`, clean tree.
- Noise check (#82), passed: C on smoke, two back-to-back runs. Median `model_ms` and `e2e_ms` within 5% of the first
  run's: greedy +1.1%, k = 2 +2.1%.

## Correctness (#80)

From `reports/decoder_correctness.md`:

| set | k | rows | mismatches | near-tie | needs review |
|---|---|---|---|---|---|
| validation, decision-only | 2 | 750 | 6 | 6 | 0 |
| validation, decision-only | 4 | 750 | 7 | 7 | 0 |
| smoke, with the explanation | 2 | 32 | 27 | 27 | 0 |
| smoke, with the explanation | 4 | 32 | 27 | 27 | 0 |

## Timing

Run `20261206-0704-benchmark-77d59615` (`configs/decode/finalists_validation.yaml`): validation decision-only,
750 rows x 2 repeats, batch size 1. Times in ms.

| decoder | e2e p50 | e2e p95 | speedup e2e | peak reserved GiB | acceptance % | tokens / full forward |
|---|---|---|---|---|---|---|
| greedy (E-AR) | 1417 | 2592 | 1.00 | 15.55 | - | - |
| E-SSD k=2 | 1161 | 2028 | 1.26 | 15.55 | 93.2 | 2.86 |
| E-SSD k=4 | 965 | 1709 | 1.45 | 15.55 | 94.4 | 4.78 |

## The rule, step by step

1. Correctness: k = 2 and k = 4 both pass, since every mismatch is a traced near-tie.
2. Memory: both fit in the 40 GB GPU (15.55 GiB reserved).
3. The lowest median end-to-end latency is k = 4 (965 ms). It is faster than E-AR (1417 ms), so the gain is 1.45x.

Chosen: k = 4.

## Notes

- On validation, E-SSD's decisions differ from E-AR's on 3 rows (k = 2) and 2 rows (k = 4) of 750.
  - Lenient unsafe F1: 88.7 (E-AR), 88.6 (k = 2), 88.5 (k = 4).
  - AUPRC: 96.5 for all three.
- A first benchmark run, `20261204-1906-benchmark-77d59615`, stopped at the VM's 4 h limit before finishing and is
  not used.
- Not done before the deadline:
  - E-SSD's frozen test configs and the `frozen-final` tag (#84).
  - E-SSD on the test sets (#85; E-AR ran at C's settings, protocol.md, Extension).
  - The final W1 / W2 benchmark (#89).
