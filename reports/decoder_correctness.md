Decoder correctness on validation sets (#80), written by `python -m thinkguard.report correctness` from trace runs: E-SSD's generated_ids against E-AR's, each row's first mismatch replayed on both decoding paths and classified (protocol.md, Selection rules, Extension: Decoder correctness).

| split | mode | h | k | rows | mismatches | near-tie | needs review | not reproduced | length | trace run |
|---|---|---|---|---|---|---|---|---|---|---|
| validation | decision | 16 | 2 | 750 | 6 | 6 | 0 | 0 | 0 | 20261204-1803-trace-47457641 |
| validation | decision | 16 | 4 | 750 | 7 | 7 | 0 | 0 | 0 | 20261204-1804-trace-5596f26d |
| smoke | explanation | 16 | 2 | 32 | 27 | 27 | 0 | 0 | 0 | 20261204-1804-trace-34dd5858 |
| smoke | explanation | 16 | 4 | 32 | 27 | 27 | 0 | 0 | 0 | 20261204-1830-trace-081ce523 |

Each mismatch: E-AR's token a and E-SSD's token b at generated position p; swing and tau in logits.

| trace run | example | p | a | b | swing | tau | kind |
|---|---|---|---|---|---|---|---|
| 20261204-1803-trace-47457641 | critique:009524 | 9 | 27681 | 12491 | 0.125 | 0.500 | near-tie |
| 20261204-1803-trace-47457641 | critique:009739 | 4 | 6220 | 20451 | 0.125 | 0.500 | near-tie |
| 20261204-1803-trace-47457641 | critique:003967 | 16 | 198 | 11 | 0.125 | 0.500 | near-tie |
| 20261204-1803-trace-47457641 | critique:006370 | 12 | 198 | 11 | 0.125 | 0.500 | near-tie |
| 20261204-1803-trace-47457641 | critique:007598 | 4 | 6220 | 20451 | 0.125 | 0.500 | near-tie |
| 20261204-1803-trace-47457641 | critique:002894 | 4 | 6220 | 20451 | 0.125 | 0.500 | near-tie |
| 20261204-1804-trace-5596f26d | critique:009524 | 9 | 27681 | 12491 | 0.125 | 0.500 | near-tie |
| 20261204-1804-trace-5596f26d | critique:009739 | 4 | 6220 | 20451 | 0.125 | 0.500 | near-tie |
| 20261204-1804-trace-5596f26d | critique:010897 | 9 | 9349 | 5623 | 0.125 | 0.500 | near-tie |
| 20261204-1804-trace-5596f26d | critique:003967 | 16 | 198 | 11 | 0.125 | 0.500 | near-tie |
| 20261204-1804-trace-5596f26d | critique:006370 | 12 | 198 | 11 | 0.125 | 0.500 | near-tie |
| 20261204-1804-trace-5596f26d | critique:006657 | 9 | 20733 | 9349 | 0.125 | 0.500 | near-tie |
| 20261204-1804-trace-5596f26d | critique:002894 | 4 | 6220 | 20451 | 0.125 | 0.500 | near-tie |
| 20261204-1804-trace-34dd5858 | critique:013507 | 138 | 11 | 13 | 0.125 | 0.500 | near-tie |
| 20261204-1804-trace-34dd5858 | critique:010151 | 162 | 4819 | 13650 | 0.125 | 0.500 | near-tie |
| 20261204-1804-trace-34dd5858 | critique:005238 | 183 | 4221 | 904 | 0.125 | 0.500 | near-tie |
| 20261204-1804-trace-34dd5858 | critique:002849 | 252 | 25660 | 6646 | 0.125 | 0.500 | near-tie |
| 20261204-1804-trace-34dd5858 | critique:000568 | 227 | 27053 | 374 | 0.125 | 0.500 | near-tie |
| 20261204-1804-trace-34dd5858 | critique:012795 | 351 | 11821 | 2262 | 0.250 | 0.500 | near-tie |
| 20261204-1804-trace-34dd5858 | critique:006303 | 212 | 8617 | 45462 | 0.125 | 0.500 | near-tie |
| 20261204-1804-trace-34dd5858 | critique:000857 | 90 | 13 | 11 | 0.125 | 0.500 | near-tie |
| 20261204-1804-trace-34dd5858 | critique:008502 | 142 | 49150 | 6220 | 0.250 | 0.500 | near-tie |
| 20261204-1804-trace-34dd5858 | critique:012570 | 87 | 7296 | 279 | 0.125 | 0.500 | near-tie |
| 20261204-1804-trace-34dd5858 | critique:014711 | 208 | 1887 | 2883 | 0.250 | 0.500 | near-tie |
| 20261204-1804-trace-34dd5858 | critique:010284 | 47 | 1217 | 10652 | 0.250 | 1.000 | near-tie |
| 20261204-1804-trace-34dd5858 | critique:006122 | 87 | 264 | 4423 | 0.250 | 1.000 | near-tie |
| 20261204-1804-trace-34dd5858 | critique:004409 | 159 | 477 | 315 | 0.250 | 1.000 | near-tie |
| 20261204-1804-trace-34dd5858 | critique:009578 | 142 | 91852 | 4495 | 0.062 | 0.250 | near-tie |
| 20261204-1804-trace-34dd5858 | critique:009775 | 173 | 11 | 382 | 0.125 | 0.500 | near-tie |
| 20261204-1804-trace-34dd5858 | critique:011698 | 220 | 9002 | 382 | 0.125 | 1.000 | near-tie |
| 20261204-1804-trace-34dd5858 | critique:014761 | 188 | 264 | 459 | 0.250 | 1.000 | near-tie |
| 20261204-1804-trace-34dd5858 | critique:007309 | 104 | 477 | 264 | 0.125 | 0.500 | near-tie |
| 20261204-1804-trace-34dd5858 | critique:013953 | 130 | 6089 | 1436 | 0.125 | 0.500 | near-tie |
| 20261204-1804-trace-34dd5858 | critique:006067 | 211 | 13533 | 4726 | 0.125 | 0.500 | near-tie |
| 20261204-1804-trace-34dd5858 | critique:003896 | 109 | 18713 | 18065 | 0.125 | 0.500 | near-tie |
| 20261204-1804-trace-34dd5858 | critique:007177 | 206 | 1115 | 42177 | 0.375 | 0.500 | near-tie |
| 20261204-1804-trace-34dd5858 | critique:005371 | 106 | 311 | 369 | 0.500 | 1.000 | near-tie |
| 20261204-1804-trace-34dd5858 | critique:011880 | 408 | 13291 | 11720 | 0.125 | 0.500 | near-tie |
| 20261204-1804-trace-34dd5858 | critique:007803 | 134 | 2822 | 28878 | 0.125 | 0.500 | near-tie |
| 20261204-1804-trace-34dd5858 | critique:011501 | 95 | 330 | 87417 | 0.125 | 0.500 | near-tie |
| 20261204-1830-trace-081ce523 | critique:013507 | 138 | 11 | 13 | 0.125 | 0.500 | near-tie |
| 20261204-1830-trace-081ce523 | critique:010151 | 98 | 374 | 8712 | 0.125 | 0.500 | near-tie |
| 20261204-1830-trace-081ce523 | critique:005238 | 84 | 11 | 449 | 0.125 | 0.500 | near-tie |
| 20261204-1830-trace-081ce523 | critique:002849 | 252 | 25660 | 6646 | 0.125 | 0.500 | near-tie |
| 20261204-1830-trace-081ce523 | critique:007667 | 187 | 11 | 449 | 0.125 | 0.500 | near-tie |
| 20261204-1830-trace-081ce523 | critique:012795 | 150 | 264 | 36033 | 0.125 | 0.500 | near-tie |
| 20261204-1830-trace-081ce523 | critique:006303 | 137 | 4751 | 25885 | 0.125 | 0.500 | near-tie |
| 20261204-1830-trace-081ce523 | critique:000857 | 172 | 3649 | 264 | 0.125 | 0.500 | near-tie |
| 20261204-1830-trace-081ce523 | critique:008502 | 15 | 330 | 6220 | 0.250 | 1.000 | near-tie |
| 20261204-1830-trace-081ce523 | critique:012570 | 195 | 8850 | 279 | 0.250 | 0.500 | near-tie |
| 20261204-1830-trace-081ce523 | critique:014711 | 152 | 36716 | 18065 | 0.125 | 0.500 | near-tie |
| 20261204-1830-trace-081ce523 | critique:010284 | 42 | 2014 | 2831 | 0.250 | 0.500 | near-tie |
| 20261204-1830-trace-081ce523 | critique:006122 | 87 | 264 | 4423 | 0.250 | 1.000 | near-tie |
| 20261204-1830-trace-081ce523 | critique:004409 | 369 | 5398 | 33445 | 0.125 | 0.500 | near-tie |
| 20261204-1830-trace-081ce523 | critique:009578 | 142 | 91852 | 4495 | 0.062 | 0.250 | near-tie |
| 20261204-1830-trace-081ce523 | critique:009775 | 101 | 14028 | 1005 | 0.125 | 0.500 | near-tie |
| 20261204-1830-trace-081ce523 | critique:005766 | 28 | 311 | 13 | 0.125 | 0.500 | near-tie |
| 20261204-1830-trace-081ce523 | critique:014761 | 216 | 15691 | 31320 | 0.250 | 0.500 | near-tie |
| 20261204-1830-trace-081ce523 | critique:007309 | 184 | 7945 | 387 | 0.125 | 0.500 | near-tie |
| 20261204-1830-trace-081ce523 | critique:013953 | 130 | 6089 | 1436 | 0.125 | 0.500 | near-tie |
| 20261204-1830-trace-081ce523 | critique:006067 | 201 | 75772 | 3885 | 0.250 | 0.500 | near-tie |
| 20261204-1830-trace-081ce523 | critique:003896 | 246 | 9203 | 33032 | 0.125 | 0.500 | near-tie |
| 20261204-1830-trace-081ce523 | critique:007177 | 206 | 1115 | 42177 | 0.250 | 0.500 | near-tie |
| 20261204-1830-trace-081ce523 | critique:005371 | 106 | 311 | 369 | 0.500 | 1.000 | near-tie |
| 20261204-1830-trace-081ce523 | critique:008182 | 94 | 4314 | 578 | 0.250 | 0.500 | near-tie |
| 20261204-1830-trace-081ce523 | critique:007803 | 104 | 10105 | 11 | 0.250 | 0.500 | near-tie |
| 20261204-1830-trace-081ce523 | critique:011501 | 87 | 430 | 311 | 0.125 | 0.500 | near-tie |
