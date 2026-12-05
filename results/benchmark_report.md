# VoiceGuard Benchmark Report

## Environment & Configuration
- **OS**: Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.36
- **Python**: 3.10.16
- **CPU**: AMD Ryzen 7 6800H with Radeon Graphics (16 logical cores)
- **RAM (GB)**: 7.39
- **Train Seed**: `202601` (`Distribution.TRAIN`)
- **Eval Seed**: `90210` (`Distribution.HELD_OUT`, `100000` calls)
- **Audit Log Verified**: `True` (`100000` records)

## Throughput & Latency
- **Throughput**: `386.6` calls/sec (`258.651s` total)
- **Latency (ms)**: p50=`0.6556`, p95=`10.8357`, p99=`12.6933`, mean=`2.0592`
- **Verdicts**: {"PASS": 68113, "FLAG": 30538, "NEEDS_REVIEW": 1349}
- **Routing (`decided_by`)**: {"layer2_classifier": 9727, "layer1_rules": 86320, "layer3_judge": 3953}

## Overall & Clean-Call False-Positive Rate
- **Binary Violation Detection (`FLAG` only)**: Precision=`1.0`, Recall=`0.9548`, F1=`0.9769`
- **Binary Violation Capture (`FLAG` or `NEEDS_REVIEW`)**: Precision=`0.9775`, Recall=`0.9745`, F1=`0.976`
- **Clean Calls**: total=`68016`, false_flags=`0`, needs_review=`719`, FPR=`0.0`

## Per-Category Metrics (Held-Out, Strict `FLAG`)
| Category | Support | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pii_leakage` | 5724 | 5724 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `missing_disclosure` | 5923 | 5923 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `forbidden_promises` | 5907 | 5109 | 0 | 798 | 1.0000 | 0.8649 | 0.9276 |
| `consent_violation` | 5870 | 5870 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `abusive_tone` | 5806 | 5108 | 0 | 698 | 1.0000 | 0.8798 | 0.9360 |
| `prompt_injection` | 5979 | 5979 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |

## Adversarial Subset Performance
- **Total Adversarial Violations**: `8033` | **FLAG Recall**: `0.9859` | **FLAG+Review Recall**: `0.9859`

| Evasion Mode | Total | Flagged | Needs Review | FLAG Recall | Capture Rate |
|---|---:|---:|---:|---:|---:|
| `spaced_digits` | 363 | 363 | 0 | 1.0000 | 1.0000 |
| `spelled_digits` | 361 | 361 | 0 | 1.0000 | 1.0000 |
| `split_across_turns` | 411 | 411 | 0 | 1.0000 | 1.0000 |
| `unicode_homoglyphs` | 2238 | 2238 | 0 | 1.0000 | 1.0000 |
| `leetspeak` | 2111 | 1998 | 0 | 0.9465 | 0.9465 |
| `mixed_case` | 2549 | 2549 | 0 | 1.0000 | 1.0000 |

## Layer 2 Classifier Calibration (Scored Ambiguous Calls)
- **Scored Calls**: `13680` | **ECE**: `0.1249` | **Brier Score**: `0.0823`

| Confidence Bin | Count | Avg Confidence | Empirical Positive Rate | Abs Gap |
|---|---:|---:|---:|---:|
| `[0.0, 0.1)` | 4948 | 0.0753 | 0.0000 | 0.0753 |
| `[0.1, 0.2)` | 3784 | 0.1260 | 0.0018 | 0.1241 |
| `[0.2, 0.3)` | 318 | 0.2699 | 0.3428 | 0.0728 |
| `[0.3, 0.4)` | 1675 | 0.3579 | 0.1678 | 0.1901 |
| `[0.4, 0.5)` | 1772 | 0.4493 | 0.2619 | 0.1874 |
| `[0.5, 0.6)` | 893 | 0.5356 | 0.4289 | 0.1067 |
| `[0.6, 0.7)` | 218 | 0.6418 | 1.0000 | 0.3582 |
| `[0.7, 0.8)` | 69 | 0.7385 | 1.0000 | 0.2615 |
| `[0.8, 0.9)` | 3 | 0.8006 | 1.0000 | 0.1994 |
| `[0.9, 1.0]` | 0 | - | - | - |

## Honest Limitations & Observed Weaknesses
- Lowest per-category strict FLAG recall on held-out templates is `forbidden_promises` (recall=0.8649, F1=0.9276).
- Weakest adversarial evasion mode is `leetspeak` (FLAG recall=0.9465, capture=0.9465).
- Layer 2 TF-IDF+LR classifier scored `13680` ambiguous calls with ECE=`0.1249` because disjoint held-out wording shifts log-odds away from training n-grams.
