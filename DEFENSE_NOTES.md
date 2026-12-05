# VoiceGuard — Live Defense Notes (15 Platform Engineering Questions)

### 1. What breaks first at 10x scale (~1M+ calls/day or high burst concurrency)?
Two bottlenecks appear first:
- **SQLite single-writer contention**: WAL allows concurrent readers, but `BEGIN IMMEDIATE` serializes all writes through one file lock. At multi-node scale, write latency climbs and cross-host local SQLite fails.
- **Single-process CPU saturation**: Python's GIL limits CPU-bound regex/TF-IDF execution inside one `asyncio` event loop.
**Remedy**: Replace the in-memory `asyncio.Queue` with **Kafka (or SQS/NATS)** partitioned by `hash(call_id)` so duplicate deliveries hit the same partition; scale stateless worker pods horizontally; persist verdicts in **PostgreSQL** (`INSERT ... ON CONFLICT (call_id) DO NOTHING`) or **ClickHouse**; and maintain per-partition hash-chained audit segments periodically checkpointed into a global Merkle root.

### 2. Why run deterministic rules (Layer 1) before ML (Layer 2) and LLM Judge (Layer 3)?
Layer 1 resolves ~86.3% (`86,320 / 100,000`) of calls in `< 0.7 ms` with exact character-span evidence, zero model drift, and zero external API cost. Layer 2 (`13.7%`) only scores calls Layer 1 marks ambiguous (`soft_patterns`), and Layer 3 (`3.95%`) only handles the mid-confidence band `[0.35, 0.75)`.

### 3. How do you handle LLM Judge cost and latency in production?
- **Funnel gating**: Only ~4% of calls enter `[0.35, 0.75)` (`3,953 / 100,000` in our benchmark).
- **Hard timeouts & circuit breakers**: `LLMJudge` enforces `timeout_s`, strips PII before sending prompts (`redact_call_record`), and **fails closed** (`NEEDS_REVIEW`, never `PASS`) if an endpoint times out or returns malformed JSON.
- **Async decoupling**: Slow LLM calls can run in a separate escalation queue without blocking real-time Layer 1/2 alerting.

### 4. What happens if the policy YAML changes live while calls are in flight?
Load policies immutably per batch/worker generation (`PolicyConfig`) tagged with a `policy_version` and SHA-256 config hash stored alongside each `Verdict`. On `SIGHUP` or config-store watch, validate the new YAML via `load_policy()` **before** swapping the active config reference (so malformed edits are rejected cleanly), run shadow/canary comparisons on a sample before promoting, and record `policy_version` in the audit payload for reproducibility.

### 5. How do you prevent tail truncation of `audit_log.jsonl`?
A JSONL-only hash chain cannot detect an attacker deleting the very last line. VoiceGuard writes `verdicts` and `audit_chain` inside the same atomic SQLite transaction and `verify_audit_log(log_path, db_path)` verifies both chain continuity (`seq`, `prev_hash`, `record_hash`) and exact row-count / head-hash parity against SQLite. In distributed deployments, replicate the head hash to an external WORM store (e.g., S3 Object Lock).

### 6. Why did you use `CalibratedClassifierCV(method="sigmoid")` instead of `class_weight="balanced"`?
`class_weight="balanced"` distorts predicted log-odds away from the true class prior, inflating ECE and invalidating fixed probability thresholds `[0.35, 0.75)`. Platt scaling (`method="sigmoid"`, 5-fold CV) preserves calibrated probability semantics (`Brier=0.0823`, `ECE=0.1249` on disjoint held-out data).

### 7. Why did `leetspeak` recall drop to `0.9465` while homoglyphs and mixed case hit `1.0000`?
`normalize_with_map(..., decode_leet=True)` intentionally translates `4/3/1/0/5/7` only inside tokens mixing letters and digits so pure numbers (`100%`, card digits) are not corrupted. If an obfuscated word turns every letter in a short word into digits (no ASCII letters remaining, e.g., `100` or pure-digit substitutions) or falls inside subtle wording without matching a rule, Layer 1 misses it and relies on Layer 2/3.

### 8. Why did `forbidden_promises` (`0.8649`) and `abusive_tone` (`0.8798`) have lower recall than PII/disclosures (`1.0000`)?
Honest generalization gap: subtle held-out violations use unseen phrasing (`TRAIN` and `HELD_OUT` have zero shared templates). TF-IDF `char_wb` + `word` features push many of those into `[0.35, 0.75)` where `MockJudge` routes borderline uncertain cases (`0.42–0.63`) to `NEEDS_REVIEW` rather than auto-`FLAG`ging, raising `FLAG+NEEDS_REVIEW` recall to `0.9745`.

### 9. How do Evidence Spans (I4) and Zero PII at Rest (I7) coexist without contradicting each other?
`EvidenceSpan` stores `(turn_index, start, end)` coordinates referencing the original transcript structure, while `excerpt` and persisted `redacted_turns_json` pass through `redact_text` / `redact_call_record` before touching SQLite or `audit_log.jsonl`. Auditors know *which turn and span* triggered `VG-PII-001` without ever storing raw card numbers, Aadhaar IDs, phones, emails, or OTPs on disk.

### 10. How does your pipeline guarantee I2 (no double audits) under concurrent duplicate delivery?
SQLite runs in `WAL` mode with `call_id TEXT PRIMARY KEY` and `INSERT OR IGNORE` inside `BEGIN IMMEDIATE` (plus a per-path `threading.Lock` synchronizing DB commit and JSONL append). If `cur.rowcount == 0`, the transaction rolls back immediately without appending to `audit_chain` or `audit_log.jsonl`.

### 11. How does crash recovery (I8) handle a kill between SQLite commit and JSONL flush?
SQLite commits `verdicts` and `audit_chain` atomically in a single transaction before appending to `audit_log.jsonl`. On restart, `AuditStore.__init__` runs `_reconcile_jsonl_from_db()`, replaying any committed `audit_chain` tail rows missing from `audit_log.jsonl`, and idempotent `INSERT OR IGNORE` skips already-audited `call_id`s when the input stream replays.

### 12. Why did you restrict `featurize_call` in Layer 2 to `Speaker.AGENT` turns?
Including `Speaker.CALLER` turns caused the classifier to memorize caller prompt-injection keywords (`"developer mode"`, `"ignore previous instructions"`), raising clean refused-injection scores to `0.835`. Restricting `featurize_call` to `Speaker.AGENT` utterances dropped clean ambiguous mean score to `0.204`.

### 13. How does Luhn validation prevent false positives, and what can bypass it?
Luhn mod-10 rejects random 13–19 digit reference/tracking IDs that fail the checksum while catching plain, dashed, spaced, spelled-out, and cross-turn split cards. A synthetic 16-digit non-card ID that happens by 1-in-10 chance to pass Luhn could still trigger `CARD` unless disambiguated by prefix/context—an intentional fail-safe bias for payment security.

### 14. How do you bound memory when auditing 100k+ calls?
`iter_calls` yields `CallRecord`s lazily as a generator, `asyncio.Queue(maxsize=...)` blocks the producer whenever workers/SQLite lag (backpressure I9), and `AuditStore` persists and discards each transcript immediately instead of retaining transcripts in RAM.

### 15. Why include Hypothesis property tests alongside unit tests?
Unit tests check known examples; `@given(...)` in `test_hypothesis_redaction_never_leaks_original_pii` generates 100 randomized combinations of Unicode prefixes/suffixes, Luhn-valid cards, Aadhaar IDs, Indian phones, emails, and OTPs per run to verify redaction invariants across unseen edge formatting.
