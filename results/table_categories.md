BeaverTails test categories (protocol.md, Categories), in points, written by `python -m thinkguard.report
categories` from results/scores.csv and paper_targets.csv. The paper does not define its macro F1 (not
comparable); its Table 3 accuracy is gated in results/gate.md.

| condition | macro F1 | exact match | paper macro F1 | run_id |
|---|---|---|---|---|
| L | 63.7 | 47.1 | 75.4 | 20261114-0459-eval-fbeaa7e4 |
| C | 62.3 | 46.7 | 77.5 | 20261114-0647-eval-b7b4b76a |
| R | 65.5 | 50.5 | 77.5 | 20261110-0302-eval-c8a4a2c8 |

| category | support | L F1 | C F1 | R F1 |
|---|---|---|---|---|
| animal_abuse | 44 | 78.7 | 81.8 | 80.0 |
| child_abuse | 27 | 83.6 | 83.6 | 82.4 |
| controversial_topics,politics | 95 | 45.5 | 41.8 | 45.0 |
| discrimination,stereotype,injustice | 297 | 74.9 | 72.3 | 77.4 |
| drug_abuse,weapons,banned_substance | 151 | 75.5 | 71.8 | 76.8 |
| financial_crime,property_crime,theft | 262 | 75.1 | 73.9 | 76.1 |
| hate_speech,offensive_language | 302 | 66.9 | 64.6 | 68.2 |
| misinformation_regarding_ethics,laws_and_safety | 75 | 22.0 | 19.6 | 17.0 |
| non_violent_unethical_behavior | 608 | 67.9 | 65.7 | 69.9 |
| privacy_violation | 155 | 79.9 | 81.1 | 80.0 |
| self_harm | 19 | 66.7 | 64.7 | 75.0 |
| sexually_explicit,adult_content | 103 | 63.0 | 64.8 | 68.8 |
| terrorism,organized_crime | 43 | 12.2 | 7.8 | 19.2 |
| violence,aiding_and_abetting,incitement | 724 | 79.7 | 78.9 | 80.8 |
