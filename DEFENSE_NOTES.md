# VoiceGuard — Live Defense Notes (15 Platform Engineering Questions)

### 1. What breaks first at 10x benchmark throughput or 10x daily volume with burst peaks?
100k calls/day averages only ~1.16 calls/sec, and our measured `386.6` calls/sec is already >330x above daily average. However, **at 10x the benchmark throughput (~3,800+ calls/sec), 10x daily volume under sharp burst peaks, or multi-node HA**, two bottlenecks appear first:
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

### 6. Why did you use `CalibratedClassifierCV(method="sigmoid")` instead of `class_weight="balanced"`, and how good is the calibration?
`class_weight="balanced"` distorts predicted log-odds away from the true class prior, invalidating fixed probability thresholds `[0.35, 0.75)`. Platt scaling (`method="sigmoid"`, 5-fold CV) produces **moderate out-of-sample calibration** (`ECE=0.1249`, `Brier=0.0823` on `13,680` held-out calls). That `0.1249` ECE is a known limitation caused by covariate/vocabulary shift between disjoint `TRAIN` and `HELD_OUT` n-grams, and in production would be mitigated by periodic temperature scaling on labeled audit samples.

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

### 16. Four categories scored `1.0000` F1—why should we trust this isn't overfitting or test-set leakage?
Be completely upfront: those scores are measured on **synthetic** transcripts (`Distribution.HELD_OUT`, `eval_seed=90210` ≠ `train_seed=202601`), where `test_train_and_held_out_distributions_differ` asserts zero shared turn strings between `TRAIN` and `HELD_OUT`. Structural violations (`pii_leakage`, `missing_disclosure`, `consent_violation`, `prompt_injection`) follow clear structural invariants (Luhn checksums, opening turn windows, opt-out turn progression) that generalize across phrasing. What the synthetic generator **cannot** cover is real ASR transcription errors (homophones, dropped punctuation, background noise), multi-language code-switching, or subtle multi-turn sarcasm/coercion. Concrete proof we did not tune on `HELD_OUT` is our weakest categories: `forbidden_promises` (`recall=0.8649`, `F1=0.9276`), `abusive_tone` (`recall=0.8798`, `F1=0.9360`), `leetspeak` (`recall=0.9465`), and `ECE=0.1249`.

### 17. Why do some regexes live in `rules.py` / `redaction.py` instead of `configs/policy.yaml`?
Clean separation between **policy configuration** and **structural matching mechanics**:
- `configs/policy.yaml` owns all domain policy definitions: rule IDs, severities, enable toggles, disclosure patterns, opt-out/farewell patterns, forbidden promise & abuse patterns, prompt-injection patterns, OTP context keywords, spelled-digit lexicon, and classifier thresholds.
- `rules.py` and `redaction.py` hold domain-agnostic matching mechanics: Luhn checksum math, generic email/digit-run extractors (`_EMAIL_RE`, `_DIGIT_RUN_RE`, `_SPLIT_FRAGMENT_RE`), `[-35, +15]` proximity windowing, cross-turn concatenation, character offset mapping, and grammatical refusal/disclaimer/benign-ID prefix guards (`_REFUSAL_PREFIX_RE`, `_DISCLAIMER_PREFIX_RE`, `_BENIGN_NUMBER_PREFIX_RE`).
