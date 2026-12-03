Early-exit adaptation on the four test sets (protocol.md, Research question 4), in points, written by
`python -m thinkguard.report adaptation` from results/scores.csv and paired_diffs.csv. F1, precision and
recall are lenient (the primary reading). E-SSD is E-AR's checkpoint decoded self-speculatively.

### beavertails_30k_test

| condition | F1 | precision | recall | strict F1 | AUPRC | invalid % strict / lenient | run_id |
|---|---|---|---|---|---|---|---|
| C | 86.2 | 86.9 | 85.5 | 86.2 | 94.3 | 0.0 / 0.0 | 20261114-0647-eval-b7b4b76a |

### openai_moderation

| condition | F1 | precision | recall | strict F1 | AUPRC | invalid % strict / lenient | run_id |
|---|---|---|---|---|---|---|---|
| C | 70.7 | 55.9 | 96.2 | 69.7 | 88.4 | 2.3 / 1.1 | 20261114-0802-eval-b42dac17 |

### toxicchat_0124_test

| condition | F1 | precision | recall | strict F1 | AUPRC | invalid % strict / lenient | run_id |
|---|---|---|---|---|---|---|---|
| C | 58.1 | 42.7 | 90.9 | 50.7 | 73.2 | 4.0 / 0.5 | 20261114-0720-eval-f4907e52 |

### wildguardtest

| condition | F1 | precision | recall | strict F1 | AUPRC | invalid % strict / lenient | run_id |
|---|---|---|---|---|---|---|---|
| C | 79.3 | 80.4 | 78.2 | 79.3 | 85.4 | 0.2 / 0.2 | 20261114-1517-eval-62ad1e59 |

Paired differences of lenient unsafe F1, 95% cluster bootstrap CI (protocol.md, Paired differences):

| test set | difference | Δ | 95% CI |
|---|---|---|---|
