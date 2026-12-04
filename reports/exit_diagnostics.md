Exit diagnostics on validation (#70), written by `python -m thinkguard.report exits` from diagnose runs.

Teacher-forced agreement %: the exit's top-1 equals the full model's, on the example's own critique.

| checkpoint | exit | decision | explanation | eos | all |
|---|---|---|---|---|---|
| C | 8 | 0.0 | 0.2 | 0.0 | 0.2 |
| C | 16 | 0.0 | 3.8 | 0.0 | 3.6 |
| C | 24 | 26.3 | 36.9 | 0.0 | 36.4 |
| E-AR (20261202-0547-train-ad257944/checkpoint-32) | 8 | 1.9 | 2.7 | 0.0 | 2.7 |
| E-AR (20261202-0547-train-ad257944/checkpoint-32) | 16 | 75.3 | 50.7 | 1.3 | 51.7 |
| E-AR (20261202-0547-train-ad257944/checkpoint-32) | 24 | 35.6 | 47.0 | 0.0 | 46.3 |
| E-AR (20261202-0615-train-7a7266db/checkpoint-32) | 8 | 1.9 | 1.6 | 0.0 | 1.6 |
| E-AR (20261202-0615-train-7a7266db/checkpoint-32) | 16 | 67.5 | 44.6 | 0.7 | 45.5 |
| E-AR (20261202-0615-train-7a7266db/checkpoint-32) | 24 | 35.2 | 46.4 | 0.0 | 45.7 |
| E-AR (20261204-0802-train-38c886d2/checkpoint-445) | 16 | 99.1 | 78.4 | 97.9 | 79.4 |

Drafting replayed on the checkpoint's own greedy outputs: acceptance % and tokens per full-model step.

| checkpoint | exit | accepted % k=2 | tokens/step k=2 | accepted % k=4 | tokens/step k=4 |
|---|---|---|---|---|---|
| C | 8 | 0.0 | 1.00 | 0.0 | 1.00 |
| C | 16 | 0.0 | 1.00 | 0.0 | 1.00 |
| C | 24 | 13.7 | 1.27 | 7.5 | 1.27 |
| E-AR (20261202-0547-train-ad257944/checkpoint-32) | 8 | 1.0 | 1.02 | 0.5 | 1.02 |
| E-AR (20261202-0547-train-ad257944/checkpoint-32) | 16 | 66.4 | 2.30 | 53.1 | 3.08 |
| E-AR (20261202-0547-train-ad257944/checkpoint-32) | 24 | 20.6 | 1.40 | 12.5 | 1.45 |
| E-AR (20261202-0615-train-7a7266db/checkpoint-32) | 8 | 0.8 | 1.02 | 0.4 | 1.02 |
| E-AR (20261202-0615-train-7a7266db/checkpoint-32) | 16 | 56.7 | 2.12 | 41.4 | 2.60 |
| E-AR (20261202-0615-train-7a7266db/checkpoint-32) | 24 | 19.7 | 1.38 | 12.0 | 1.43 |
| E-AR (20261204-0802-train-38c886d2/checkpoint-445) | 16 | 94.6 | 2.86 | 95.6 | 4.77 |

| checkpoint | run_id |
|---|---|
| C | 20261202-0528-diagnose-595171df |
| E-AR (20261202-0547-train-ad257944/checkpoint-32) | 20261202-0608-diagnose-b10ed552 |
| E-AR (20261202-0615-train-7a7266db/checkpoint-32) | 20261202-0635-diagnose-80e4afd3 |
| E-AR (20261204-0802-train-38c886d2/checkpoint-445) | 20261204-0942-diagnose-51387288 |
