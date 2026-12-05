# VoiceGuard — AI Voice Agent Safety & Invariant Verification

> Phase 6 update. Architecture diagram and benchmark numbers will be added in Phases 7–8.

## Quick Start

```bash
make run
```

## Run Tests

```bash
make test
```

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
