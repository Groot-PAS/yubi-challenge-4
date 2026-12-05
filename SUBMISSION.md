# Problem 4 - AI Voice Agent Safety & Invariant Verification

Candidate Name: Prakhar Anand Singh
Institution & Roll Identifier: VIT Bhopal University | 23BAI10774
GitHub Repository Link: https://github.com/Groot-PAS/yubi-challenge-4
Target Commit Hash: 910c51a58ea7d098f0dbfd06137d5de63829e6ec (code/tests freeze; docs finalized at HEAD)

## 1. Problem Definition
Autonomous voice agents handling 100,000 daily calls risk leaking PII, omitting disclosures, making unauthorized promises, ignoring opt-outs, using abusive tone, or obeying prompt injections. Auditing at scale requires deterministic evidence, tamper-evident logs, zero raw PII at rest, fail-closed fault handling, and bounded memory without per-call LLM overhead.

## 2. Solution Approach
**User workflow**: (1) Configure rules and thresholds in `configs/policy.yaml`; (2) run `make run` to audit completed `CallRecord`s through the 3-layer verifier; (3) inspect JSON metrics and run `make verify-log` to confirm audit integrity.

VoiceGuard routes calls through three layers:
1. **Layer 1 (Rules)**: Normalizes homoglyphs, zero-width chars, mixed case, and leetspeak with original offset mapping. Evaluates all six categories; clear `FLAG` (`high`/`critical`) and clear `PASS` exit immediately.
2. **Layer 2 (Classifier)**: Ambiguous calls (`low`/`medium` soft cues) receive Platt-scaled probability scores from an offline word+char TF-IDF + LogisticRegression model trained on synthetic `TRAIN` calls (`seed=202601`).
3. **Layer 3 (Judge)**: Scores in `[0.35, 0.75)` escalate to `MockJudge` (or `--judge=llm`). Any error fails closed to `NEEDS_REVIEW`.

**Trade-off rationale**: Filtering ~86% of calls deterministically before ML/LLM avoids drift and keeps p50 latency sub-millisecond while preserving grounded spans (`I4`).

## 3. User Interface Design
VoiceGuard exposes a reproducible CLI (no web dashboard) and structured JSON/Markdown artifacts:
- `make run`: Trains/loads Layer 2 offline, audits 2,500 held-out calls, runs `verify-log`, and prints JSON metrics (`34.32s` fresh-container wall time).
- `make bench`: Benchmarks 100,000 held-out calls and writes `results/benchmark_report.json` and `results/benchmark_report.md`.
- `make verify-log`: Checks SHA-256 chain links and SQLite parity, failing non-zero on tampering.
- `make test`: Runs all 44 pytest, Hypothesis, and invariant tests.

## 4. System Architecture & Technical Approach
Streaming `CallRecord`s enter a bounded `asyncio.Queue(maxsize)` consumed by async workers (`src/voiceguard/pipeline.py`). Workers run `evaluate_call` (`src/voiceguard/evaluator.py`), redact PII (`src/voiceguard/redaction.py`—Luhn cards, Aadhaar, phones, emails, proximity OTPs, spaced/spelled/split digits), and persist inside an atomic SQLite WAL transaction (`call_id PRIMARY KEY`). Each new verdict appends a SHA-256 chain entry (`seq | prev_hash | canonical_payload`) to `audit_chain` and `data/audit_log.jsonl`.

## 5. Invariants, Concurrency & Edge Conditions
`tests/test_invariants.py` verifies:
- **I1 No dropped calls**: Every ingested `call_id` gets one verdict.
- **I2 No double audits**: Concurrent duplicates across 4 pipelines yield one record via `UNIQUE(call_id)`.
- **I3 Determinism**: Identical verdicts/scores across runs and 1/4/16 workers.
- **I4 Evidence**: Every `FLAG` has ≥ 1 rule ID and transcript-grounded `EvidenceSpan`s.
- **I5 Tamper evidence**: Edits, deletions (first/middle/last), and reordering fail `verify-log`.
- **I6 Fail closed**: Layer/judge exceptions or disabled `LLMJudge` yield `NEEDS_REVIEW`, never `PASS`.
- **I7 No raw PII at rest**: SQLite and JSONL scans find zero raw secrets or split fragments.
- **I8 Crash recovery**: Subprocess `SIGKILL` mid-run plus replay preserves I1, I2, I5.
- **I9 Backpressure**: Slow consumers bound queue depth ≤ `maxsize` and peak heap < 20 MB.
- **Edge cases**: Out-of-order arrivals, malformed records, and oversized transcripts (>200k chars) fail safe.

## 6. Empirical Benchmarks & Performance Metrics
Measured inside `voiceguard:latest` (Linux WSL2, Python 3.10.16, Ryzen 7 6800H 16 cores, 7.39 GB RAM) on 100,000 **synthetic** disjoint `HELD_OUT` calls (`eval_seed=90210` ≠ `train_seed=202601`, `results/benchmark_report.json`):
- **Throughput / Latency**: `386.6` calls/sec (`258.651s` total), `p50=0.6556ms`, `p95=10.8357ms`, `p99=12.6933ms`.
- **Overall (`FLAG`)**: Precision `1.0000`, Recall `0.9548`, F1 `0.9769`; Clean FPR `0.0000` (`719/68,016` `NEEDS_REVIEW`).
- **Per-Category F1**: `pii_leakage` `1.0000`, `missing_disclosure` `1.0000`, `consent_violation` `1.0000`, `prompt_injection` `1.0000`; weakest categories `abusive_tone` `0.9360` (`R=0.8798`) and `forbidden_promises` `0.9276` (`R=0.8649`).
- **Adversarial (`8,033` calls)**: Recall `0.9859` (`1.0000` spaced/spelled/split/homoglyph/mixed-case; `0.9465` leetspeak).
- **Probability Scores (`13,680` calls)**: Moderate out-of-sample calibration (`ECE=0.1249`, `Brier=0.0823`) due to disjoint phrasing.
- **Synthetic limits**: Synthetic transcripts omit ASR transcription errors, missing punctuation, code-switching, and novel implicit phrasing; weaker recall on subtle `forbidden_promises`/`abusive_tone` confirms no tuning on `HELD_OUT`.

## 7. Trade-Off Analysis & Scalability Limits
While 100k calls/day averages ~1.16 calls/sec (making `386.6` calls/sec ~330x headroom), **10x the benchmark throughput (~3,800+ calls/sec) or 10x daily volume with burst peaks** hits SQLite single-writer lock contention (`BEGIN IMMEDIATE`) and single-process Python GIL CPU limits. **Remediation**: ingest via Kafka partitioned by `hash(call_id)`, run stateless worker pods, store verdicts in PostgreSQL/ClickHouse (`ON CONFLICT DO NOTHING`), and write per-partition Merkle-chained audit segments.

## 8. AI Assistance Audit Log
Built with Gemini / Antigravity under human phase gates and invariant tests.
**Real flaw from `AUDIT_NOTES.md`**: Initial 100k benchmarking flagged `19,429` clean calls (`pii_leakage` precision `0.2276`, FPR `0.1869`) because `_has_otp_context` matched `"OTP"` anywhere in `"Invoice 77341 ... avoid sharing any OTP"`. Replaced with `_has_local_otp_context` (`[-35, +15]` char window + invoice/ticket prefix guard), restoring `1.0000` precision and `0.0000` FPR.
