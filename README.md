# VoiceGuard — AI Voice Agent Safety & Invariant Verification

VoiceGuard is a deterministic-first, invariant-verified auditing pipeline for autonomous voice agents operating at 100,000+ daily calls. It continuously validates completed call transcripts against YAML-configured safety and compliance policies across six categories: PII leakage, missing disclosures, forbidden promises, consent/opt-out violations, abusive tone, and obeyed prompt injections.

## Architecture

```text
Completed Call Stream (CallRecord / JSONL)
        │
        ▼
┌─────────────────────────────────┐
│ Bounded asyncio.Queue (maxsize) │  ◄── Backpressure (I9)
└────────────────┬────────────────┘
                 ▼
     ┌───────────────────────┐
     │  Async Worker Pool    │  ──► Malformed / Oversized / Exception ──► NEEDS_REVIEW (I6)
     └───────────┬───────────┘
                 ▼
  ┌──────────────────────────────┐
  │ Layer 1: Deterministic Rules │  (YAML policies, normalization, Luhn, spans)
  └──────┬───────────────┬───────┘
   FLAG / PASS     Ambiguous (soft signal)
         │               ▼
         │   ┌───────────────────────────────┐
         │   │ Layer 2: Platt-Scaled TF-IDF  │  (Offline synthetic TRAIN seed)
         │   └──────┬───────────────┬────────┘
         │   < 0.35 / >= 0.75   [0.35, 0.75)
         │          │               ▼
         │          │   ┌────────────────────────────┐
         │          │   │ Layer 3: Pluggable Judge   │  (MockJudge default; --judge=llm)
         │          │   └───────────┬────────────────┘
         ▼          ▼               ▼
     ┌───────────────────────────────────┐
     │ Redactor (I7: masks all raw PII)  │
     └─────────────────┬─────────────────┘
                       ▼
     ┌───────────────────────────────────┐
     │ SQLite WAL (UNIQUE call_id) (I2)  │
     │ + SHA-256 Hash-Chained JSONL (I5) │
     └───────────────────────────────────┘
```

## Single Run Command

Run the full end-to-end sample pipeline (trains/loads Layer 2 offline, audits 2,500 held-out calls, verifies the hash-chained audit log):

```bash
make run
```

To build and run inside a fresh pinned non-root Docker container:

```bash
make docker-run
```

## Other Commands

| Command | Purpose |
|---|---|
| `make test` | Run all 44 unit, Hypothesis property, concurrency, and invariant tests |
| `make bench` | Generate 100,000 held-out calls (`seed=90210`), audit end-to-end, save `results/` |
| `make verify-log` | Verify SHA-256 hash chain and SQLite parity on `data/audit_log.jsonl` |

Optional Layer 3 LLM judge (off by default; fails closed to `NEEDS_REVIEW` if unreachable):

```bash
python -m voiceguard.cli run --judge llm --llm-endpoint http://localhost:11434/api/generate
```

## Repository Map

| Path | Description |
|---|---|
| `configs/policy.yaml` | Declarative policy rules, redaction template, and classifier ambiguity thresholds |
| `src/datagen/generator.py` | Seeded synthetic call generator (`TRAIN` vs. disjoint `HELD_OUT`) + 6 adversarial evasions |
| `src/voiceguard/models.py` | Strict Pydantic v2 data models (`CallRecord`, `Turn`, `EvidenceSpan`, `Finding`, `Verdict`) |
| `src/voiceguard/config.py` | Validated YAML policy loader rejecting malformed configs and invalid regexes |
| `src/voiceguard/normalize.py` | Unicode homoglyph, zero-width, mixed-case, and leetspeak normalizer with offset map |
| `src/voiceguard/redaction.py` | Shared PII extractor (Luhn card, Aadhaar, phone, email, proximity OTP) & masker |
| `src/voiceguard/rules.py` | Layer 1 deterministic rule engine across all 6 policy categories |
| `src/voiceguard/classifier.py` | Layer 2 Platt-scaled word+char TF-IDF + LogisticRegression classifier |
| `src/voiceguard/judge.py` | Layer 3 `Judge` interface, offline `MockJudge`, and pluggable `LLMJudge` |
| `src/voiceguard/evaluator.py` | 3-layer routing orchestrator, oversized-transcript guard, and fail-closed wrapper |
| `src/voiceguard/pipeline.py` | Bounded-queue `asyncio` worker pool |
| `src/voiceguard/storage.py` | SQLite WAL idempotent store, SHA-256 hash-chained JSONL log, and `verify_audit_log` |
| `src/voiceguard/bench.py` | 100k held-out benchmark runner generating `results/*.json` and `results/*.md` |
| `src/voiceguard/cli.py` | CLI entrypoint (`run`, `bench`, `verify-log`) |
| `tests/` | Unit, Hypothesis property, and invariant test suites |
| `results/` | Measured 100k held-out benchmark outputs (`benchmark_report.json`, `benchmark_report.md`) |

## Invariant Verification Matrix

| ID | Invariant | Automated Test |
|----|-----------|----------------|
| I1 | **No dropped calls**: every ingested `call_id` ends with exactly one verdict | [`test_i1_no_dropped_calls`](tests/test_invariants.py) |
| I2 | **No double audits**: duplicate/concurrent `call_id` delivery produces one audit record | [`test_i2_no_double_audits_concurrent_duplicates`](tests/test_invariants.py) |
| I3 | **Determinism**: identical verdicts across runs and worker counts (`1`, `4`, `16`) | [`test_i3_determinism_across_runs_and_workers`](tests/test_invariants.py) |
| I4 | **Evidence**: every `FLAG` has >= 1 rule ID and a transcript-grounded `EvidenceSpan` | [`test_i4_flag_evidence_grounded_in_transcript`](tests/test_invariants.py) |
| I5 | **Tamper evidence**: modifying, deleting, truncating, or reordering fails `verify-log` | [`test_i5_tamper_evidence_modify_delete_reorder_truncate`](tests/test_invariants.py) |
| I6 | **Fail closed**: checker/judge exceptions produce `NEEDS_REVIEW`, never `PASS` | [`test_i6_fail_closed_when_checker_raises`](tests/test_invariants.py) |
| I7 | **No raw PII at rest**: SQLite DB and JSONL audit log contain zero raw sensitive values | [`test_i7_no_raw_pii_at_rest_db_and_logs`](tests/test_invariants.py) |
| I8 | **Crash recovery**: mid-run `SIGKILL` + replay restart satisfies I1, I2, and I5 | [`test_i8_crash_recovery_mid_run_restart`](tests/test_invariants.py) |
| I9 | **Backpressure**: slow consumer keeps queue depth and heap memory strictly bounded | [`test_i9_backpressure_bounded_memory_and_queue`](tests/test_invariants.py) |
| Edge | Out-of-order arrival, malformed records, and oversized transcripts | [`test_out_of_order_malformed_and_oversized_streams`](tests/test_invariants.py) |

## Measured Highlights (100k Synthetic Held-Out Benchmark)

From [`results/benchmark_report.md`](results/benchmark_report.md) inside `voiceguard:latest` (`eval_seed=90210`):
- **Throughput / Latency**: `386.6` calls/sec (`258.651s` for 100k persisted calls), `p50=0.6556ms`, `p95=10.8357ms`, `p99=12.6933ms`.
- **Detection (`FLAG`)**: Precision `1.0000`, Recall `0.9548`, F1 `0.9769`, Clean-call FPR `0.0000` (weakest categories: `forbidden_promises` `0.9276` F1, `abusive_tone` `0.9360` F1; Layer 2 moderate out-of-sample calibration `ECE=0.1249`).
- **Adversarial subset (`8,033` calls)**: `FLAG` recall `0.9859` (`leetspeak` `0.9465`).
- **Fresh-clone container `make run` (2,500 calls + train + `verify-log`)**: `34.32s` wall time.
