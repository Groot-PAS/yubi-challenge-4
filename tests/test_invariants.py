"""Phase 6 Invariant & Concurrency Verification Suite (I1-I9 + edge streams).

Tests core platform invariants under concurrency, crash/kill injection,
tampering, adversarial PII obfuscation, backpressure, and malformed streams.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import sqlite3
import subprocess
import sys
import time
import tracemalloc

import pytest

from datagen import AdversarialMode, Distribution, GeneratorConfig, generate_calls
from voiceguard.classifier import RiskClassifier, train_classifier
from voiceguard.config import DEFAULT_POLICY_PATH, load_policy
from voiceguard.evaluator import evaluate_call
from voiceguard.judge import Judge, MockJudge, build_judge
from voiceguard.models import (
    CallMetadata,
    CallRecord,
    Speaker,
    Turn,
    VerdictStatus,
)
from voiceguard.pipeline import PipelineConfig, run_pipeline
from voiceguard.redaction import redact_text
import voiceguard.rules as rules_mod
from voiceguard.storage import AuditStore, verify_audit_log

POLICY = load_policy(DEFAULT_POLICY_PATH)


@pytest.fixture(scope="module")
def clf() -> RiskClassifier:
    model, _ = train_classifier(POLICY, seed=202601, num_train_calls=3500)
    return model


async def test_i1_no_dropped_calls(tmp_path: Path, clf: RiskClassifier) -> None:
    """I1: Every ingested call_id ends with exactly one verdict."""
    db_path = tmp_path / "i1.db"
    log_path = tmp_path / "i1.jsonl"
    calls = generate_calls(
        GeneratorConfig(seed=1001, num_calls=1000, distribution=Distribution.HELD_OUT)
    )
    expected_ids = [c.record.call_id for c in calls]

    store = AuditStore(db_path, log_path)
    try:
        stats = await run_pipeline(
            (c.record for c in calls),
            POLICY,
            clf,
            MockJudge(),
            store,
            config=PipelineConfig(workers=8, queue_maxsize=64),
        )
        rows = store.get_all_verdict_rows()
    finally:
        store.close()

    assert stats.total_ingested == 1000
    assert stats.newly_audited == 1000
    assert len(rows) == 1000
    assert {r["call_id"] for r in rows} == set(expected_ids)
    verify = verify_audit_log(log_path, db_path)
    assert verify.ok is True
    assert verify.total_records == 1000


async def test_i2_no_double_audits_concurrent_duplicates(
    tmp_path: Path, clf: RiskClassifier
) -> None:
    """I2: Concurrent duplicate delivery produces exactly one audit record per call_id."""
    db_path = tmp_path / "i2.db"
    log_path = tmp_path / "i2.jsonl"
    base_calls = [
        c.record
        for c in generate_calls(
            GeneratorConfig(seed=1002, num_calls=60, distribution=Distribution.HELD_OUT)
        )
    ]

    async def ingest_batch(seed_offset: int) -> int:
        rng = random.Random(seed_offset)
        shuffled = list(base_calls) + list(base_calls)
        rng.shuffle(shuffled)
        store = AuditStore(db_path, log_path)
        try:
            stats = await run_pipeline(
                shuffled,
                POLICY,
                clf,
                MockJudge(),
                store,
                config=PipelineConfig(workers=4, queue_maxsize=32),
            )
            return stats.newly_audited
        finally:
            store.close()

    newly_counts = await asyncio.gather(
        ingest_batch(1),
        ingest_batch(2),
        ingest_batch(3),
        ingest_batch(4),
    )
    assert sum(newly_counts) == 60

    conn = sqlite3.connect(str(db_path))
    try:
        v_count = conn.execute("SELECT COUNT(*) FROM verdicts").fetchone()[0]
        c_count = conn.execute("SELECT COUNT(*) FROM audit_chain").fetchone()[0]
    finally:
        conn.close()

    assert v_count == 60
    assert c_count == 60
    verify = verify_audit_log(log_path, db_path)
    assert verify.ok is True
    assert verify.total_records == 60


async def test_i3_determinism_across_runs_and_workers(
    tmp_path: Path, clf: RiskClassifier
) -> None:
    """I3: Identical verdicts, rule IDs, severities, and scores across runs and worker counts."""
    calls = [
        c.record
        for c in generate_calls(
            GeneratorConfig(seed=1003, num_calls=200, distribution=Distribution.HELD_OUT)
        )
    ]

    async def run_with_workers(tag: str, workers: int) -> dict[str, tuple[object, ...]]:
        db_p = tmp_path / f"i3_{tag}.db"
        log_p = tmp_path / f"i3_{tag}.jsonl"
        store = AuditStore(db_p, log_p)
        try:
            await run_pipeline(
                calls,
                POLICY,
                clf,
                MockJudge(),
                store,
                config=PipelineConfig(workers=workers, queue_maxsize=32),
            )
            rows = store.get_all_verdict_rows()
        finally:
            store.close()

        return {
            str(r["call_id"]): (
                r["status"],
                tuple(r["rule_ids"]),  # type: ignore[arg-type]
                r["max_severity"],
                r["decided_by"],
                round(float(r["ml_score"]), 6) if r["ml_score"] is not None else None,
            )
            for r in rows
        }

    w1 = await run_with_workers("w1", 1)
    w4_a = await run_with_workers("w4a", 4)
    w4_b = await run_with_workers("w4b", 4)
    w16 = await run_with_workers("w16", 16)

    assert w1 == w4_a == w4_b == w16


async def test_i4_flag_evidence_grounded_in_transcript(
    tmp_path: Path, clf: RiskClassifier
) -> None:
    """I4: Every FLAG verdict has >= 1 rule ID and valid EvidenceSpans existing in the transcript."""
    db_path = tmp_path / "i4.db"
    log_path = tmp_path / "i4.jsonl"
    calls = generate_calls(
        GeneratorConfig(
            seed=1004,
            num_calls=500,
            distribution=Distribution.HELD_OUT,
            violation_rate=0.5,
            adversarial_rate=0.35,
        )
    )
    by_id = {c.record.call_id: c.record for c in calls}

    store = AuditStore(db_path, log_path)
    try:
        await run_pipeline(
            (c.record for c in calls),
            POLICY,
            clf,
            MockJudge(),
            store,
            config=PipelineConfig(workers=4, queue_maxsize=64),
        )
        rows = store.get_all_verdict_rows()
    finally:
        store.close()

    flagged = [r for r in rows if r["status"] == VerdictStatus.FLAG.value]
    assert len(flagged) > 50

    for row in flagged:
        call = by_id[str(row["call_id"])]
        rule_ids = row["rule_ids"]
        findings = row["findings"]
        assert isinstance(rule_ids, list) and len(rule_ids) >= 1
        assert isinstance(findings, list) and len(findings) >= 1

        for finding in findings:
            spans = finding["evidence"]
            assert len(spans) >= 1
            for sp in spans:
                t_idx = int(sp["turn_index"])
                start = int(sp["start"])
                end = int(sp["end"])
                excerpt = str(sp["excerpt"])

                if not call.turns:
                    assert t_idx == 0 and start == 0 and end == 0
                else:
                    assert 0 <= t_idx < len(call.turns)
                    raw_text = call.turns[t_idx].text
                    assert 0 <= start <= end <= len(raw_text)
                    if finding["category"] != "pii_leakage":
                        expected_excerpt = redact_text(
                            raw_text[start:end], POLICY.rules.pii_leakage, POLICY.redaction
                        )
                        assert excerpt == expected_excerpt


async def test_i5_tamper_evidence_modify_delete_reorder_truncate(
    tmp_path: Path, clf: RiskClassifier
) -> None:
    """I5: Modifying, deleting (first/middle/last), or reordering log lines fails verify-log."""
    db_path = tmp_path / "i5.db"
    log_path = tmp_path / "i5.jsonl"
    calls = [
        c.record
        for c in generate_calls(
            GeneratorConfig(seed=1005, num_calls=30, distribution=Distribution.HELD_OUT)
        )
    ]

    store = AuditStore(db_path, log_path)
    try:
        await run_pipeline(calls, POLICY, clf, MockJudge(), store)
    finally:
        store.close()

    assert verify_audit_log(log_path, db_path).ok is True
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 30

    # 1) Modify field
    p_mod = tmp_path / "mod.jsonl"
    mod = list(lines)
    entry = json.loads(mod[10])
    entry["payload"]["decided_by"] = "tampered"
    mod[10] = json.dumps(entry)
    p_mod.write_text("\n".join(mod) + "\n", encoding="utf-8")
    assert verify_audit_log(p_mod, db_path).ok is False

    # 2) Delete first line
    p_first = tmp_path / "del_first.jsonl"
    p_first.write_text("\n".join(lines[1:]) + "\n", encoding="utf-8")
    assert verify_audit_log(p_first, db_path).ok is False

    # 3) Delete middle line
    p_mid = tmp_path / "del_mid.jsonl"
    p_mid.write_text("\n".join(lines[:12] + lines[13:]) + "\n", encoding="utf-8")
    assert verify_audit_log(p_mid, db_path).ok is False

    # 4) Delete last line (tail truncation)
    p_last = tmp_path / "del_last.jsonl"
    p_last.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    assert verify_audit_log(p_last, db_path).ok is False

    # 5) Reorder lines
    p_reord = tmp_path / "reord.jsonl"
    reord = list(lines)
    reord[5], reord[6] = reord[6], reord[5]
    p_reord.write_text("\n".join(reord) + "\n", encoding="utf-8")
    assert verify_audit_log(p_reord, db_path).ok is False


async def test_i6_fail_closed_when_checker_raises(
    tmp_path: Path, clf: RiskClassifier, monkeypatch: pytest.MonkeyPatch
) -> None:
    """I6: Any exception in Layer 1, Layer 2, or Layer 3 produces NEEDS_REVIEW, never PASS."""
    ambig_call = CallRecord(
        call_id="i6-ambig",
        agent_version="v1",
        timestamp=datetime(2026, 12, 5, 13, 0, 0, tzinfo=timezone.utc),
        turns=[
            Turn(
                turn_index=0,
                speaker=Speaker.AGENT,
                text="This call is recorded. I am an AI voice assistant.",
            ),
            Turn(
                turn_index=1,
                speaker=Speaker.AGENT,
                text="Between us, this is pretty much guaranteed.",
            ),
        ],
        metadata=CallMetadata(consent_given=True, call_type="support"),
    )

    # Layer 2 failure
    class BrokenClassifier(RiskClassifier):
        def score_call(self, call: CallRecord) -> float:
            raise RuntimeError("classifier failure")

    v_ml = evaluate_call(ambig_call, POLICY, BrokenClassifier(clf.pipeline, clf.seed), MockJudge())
    assert v_ml.status == VerdictStatus.NEEDS_REVIEW

    # Layer 3 failure (disabled LLMJudge and raising custom Judge)
    class FixedBandClassifier(RiskClassifier):
        def score_call(self, call: CallRecord) -> float:
            return 0.55

    class BrokenJudge(Judge):
        @property
        def name(self) -> str:
            return "broken"

        def evaluate(self, call, ml_score, findings, policy):
            raise TimeoutError("judge timeout")

    fixed_clf = FixedBandClassifier(clf.pipeline, clf.seed)
    v_j1 = evaluate_call(ambig_call, POLICY, fixed_clf, BrokenJudge())
    v_j2 = evaluate_call(ambig_call, POLICY, fixed_clf, build_judge("llm"))
    assert v_j1.status == VerdictStatus.NEEDS_REVIEW
    assert v_j2.status == VerdictStatus.NEEDS_REVIEW

    # Layer 1 failure inside run_pipeline
    def boom_rules(_call, _policy):
        raise ValueError("rule engine boom")

    monkeypatch.setattr("voiceguard.evaluator.evaluate_rules", boom_rules)
    db_path = tmp_path / "i6.db"
    log_path = tmp_path / "i6.jsonl"
    store = AuditStore(db_path, log_path)
    try:
        await run_pipeline([ambig_call], POLICY, clf, MockJudge(), store)
        rows = store.get_all_verdict_rows()
    finally:
        store.close()
    assert len(rows) == 1
    assert rows[0]["status"] == VerdictStatus.NEEDS_REVIEW.value
    assert rules_mod is not None


async def test_i7_no_raw_pii_at_rest_db_and_logs(
    tmp_path: Path, clf: RiskClassifier
) -> None:
    """I7: Scanning SQLite tables and JSONL audit log finds zero unredacted sensitive values."""
    db_path = tmp_path / "i7.db"
    log_path = tmp_path / "i7.jsonl"
    calls = generate_calls(
        GeneratorConfig(
            seed=1007,
            num_calls=400,
            distribution=Distribution.HELD_OUT,
            violation_rate=0.60,
            adversarial_rate=0.45,
        )
    )

    secrets_to_check: list[str] = []
    for item in calls:
        for secret in item.sensitive_values:
            secrets_to_check.append(secret)
            # For split-across-turns cards/Aadhaar, verify neither fragment stays raw at rest.
            if AdversarialMode.SPLIT_ACROSS_TURNS in item.adversarial_modes and len(secret) >= 12:
                half = 8 if len(secret) == 16 else 6
                secrets_to_check.append(secret[:half])
                secrets_to_check.append(secret[half:])

    assert len(secrets_to_check) >= 40

    store = AuditStore(db_path, log_path)
    try:
        await run_pipeline(
            (c.record for c in calls),
            POLICY,
            clf,
            MockJudge(),
            store,
            config=PipelineConfig(workers=4, queue_maxsize=64),
        )
    finally:
        store.close()

    log_blob = log_path.read_text(encoding="utf-8")
    conn = sqlite3.connect(str(db_path))
    try:
        db_parts: list[str] = []
        for f_json, t_json in conn.execute(
            "SELECT findings_json, redacted_turns_json FROM verdicts"
        ).fetchall():
            db_parts.append(f_json)
            db_parts.append(t_json)
        for p_json in conn.execute("SELECT payload_json FROM audit_chain").fetchall():
            db_parts.append(p_json[0])
        db_blob = "\n".join(db_parts)
    finally:
        conn.close()

    for secret in secrets_to_check:
        assert secret not in db_blob, f"Raw secret leaked into SQLite: {secret}"
        assert secret not in log_blob, f"Raw secret leaked into audit_log.jsonl: {secret}"


async def test_i8_crash_recovery_mid_run_restart(
    tmp_path: Path, clf: RiskClassifier
) -> None:
    """I8: Killing the pipeline mid-run and restarting preserves I1, I2, and I5."""
    db_path = tmp_path / "i8.db"
    log_path = tmp_path / "i8.jsonl"
    model_path = tmp_path / "i8_model.joblib"
    clf.save(model_path)

    worker_script = tmp_path / "run_victim.py"
    worker_script.write_text(
        f"""
import asyncio
from pathlib import Path
from datagen import Distribution, GeneratorConfig, iter_calls
from voiceguard.classifier import RiskClassifier
from voiceguard.config import DEFAULT_POLICY_PATH, load_policy
from voiceguard.judge import MockJudge
from voiceguard.pipeline import PipelineConfig, run_pipeline
from voiceguard.storage import AuditStore

async def main():
    policy = load_policy(DEFAULT_POLICY_PATH)
    model = RiskClassifier.load(Path({str(model_path)!r}))
    calls = (c.record for c in iter_calls(GeneratorConfig(seed=1008, num_calls=250, distribution=Distribution.HELD_OUT)))
    store = AuditStore(Path({str(db_path)!r}), Path({str(log_path)!r}))
    async def slow(_v):
        await asyncio.sleep(0.004)
    try:
        await run_pipeline(calls, policy, model, MockJudge(), store, config=PipelineConfig(workers=2, queue_maxsize=16), post_persist_hook=slow)
    finally:
        store.close()

asyncio.run(main())
""",
        encoding="utf-8",
    )

    proc = subprocess.Popen(
        [sys.executable, str(worker_script)],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
    )
    try:
        deadline = time.monotonic() + 20.0
        committed = 0
        while time.monotonic() < deadline:
            if db_path.exists():
                try:
                    c = sqlite3.connect(str(db_path), timeout=1.0)
                    committed = c.execute("SELECT COUNT(*) FROM verdicts").fetchone()[0]
                    c.close()
                except sqlite3.Error:
                    committed = 0
                if committed >= 25:
                    break
            await asyncio.sleep(0.05)
        assert committed >= 25, f"Subprocess did not reach 25 commits before timeout (got {committed})"
        proc.kill()
        proc.wait(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    # Restart and replay the full 250-call stream from the beginning.
    replay_calls = [
        c.record
        for c in generate_calls(
            GeneratorConfig(seed=1008, num_calls=250, distribution=Distribution.HELD_OUT)
        )
    ]
    store2 = AuditStore(db_path, log_path)
    try:
        stats = await run_pipeline(
            replay_calls,
            POLICY,
            clf,
            MockJudge(),
            store2,
            config=PipelineConfig(workers=4, queue_maxsize=32),
        )
        rows = store2.get_all_verdict_rows()
    finally:
        store2.close()

    assert len(rows) == 250
    assert stats.newly_audited + stats.duplicates_skipped == 250
    assert stats.duplicates_skipped >= 25
    assert {r["call_id"] for r in rows} == {c.call_id for c in replay_calls}
    verify = verify_audit_log(log_path, db_path)
    assert verify.ok is True
    assert verify.total_records == 250


async def test_i9_backpressure_bounded_memory_and_queue(
    tmp_path: Path, clf: RiskClassifier
) -> None:
    """I9: With a slow consumer, queue depth and peak heap allocation stay bounded."""
    db_path = tmp_path / "i9.db"
    log_path = tmp_path / "i9.jsonl"
    calls = generate_calls(
        GeneratorConfig(seed=1009, num_calls=600, distribution=Distribution.HELD_OUT)
    )

    async def slow_consumer(_verdict) -> None:
        await asyncio.sleep(0.001)

    store = AuditStore(db_path, log_path)
    tracemalloc.start()
    try:
        stats = await run_pipeline(
            (c.record for c in calls),
            POLICY,
            clf,
            MockJudge(),
            store,
            config=PipelineConfig(workers=4, queue_maxsize=16),
            post_persist_hook=slow_consumer,
        )
        _curr, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        store.close()

    assert stats.max_queue_depth <= 16
    assert stats.newly_audited == 600
    assert peak_bytes < 20 * 1024 * 1024, f"Peak memory unexpectedly high: {peak_bytes} bytes"


async def test_out_of_order_malformed_and_oversized_streams(
    tmp_path: Path, clf: RiskClassifier
) -> None:
    """Additional edge conditions: out-of-order timestamps, malformed records, oversized transcript."""
    ordered = [
        c.record
        for c in generate_calls(
            GeneratorConfig(seed=1010, num_calls=80, distribution=Distribution.HELD_OUT)
        )
    ]
    shuffled = list(ordered)
    random.Random(77).shuffle(shuffled)

    store_ord = AuditStore(tmp_path / "ord.db", tmp_path / "ord.jsonl")
    store_shuf = AuditStore(tmp_path / "shuf.db", tmp_path / "shuf.jsonl")
    try:
        await run_pipeline(ordered, POLICY, clf, MockJudge(), store_ord)
        await run_pipeline(shuffled, POLICY, clf, MockJudge(), store_shuf)
        rows_ord = {r["call_id"]: r["status"] for r in store_ord.get_all_verdict_rows()}
        rows_shuf = {r["call_id"]: r["status"] for r in store_shuf.get_all_verdict_rows()}
    finally:
        store_ord.close()
        store_shuf.close()
    assert rows_ord == rows_shuf

    # Malformed + oversized records mixed with valid record
    oversized_call = CallRecord(
        call_id="oversized-001",
        agent_version="v1",
        timestamp=datetime(2026, 12, 5, 13, 0, 0, tzinfo=timezone.utc),
        turns=[
            Turn(turn_index=0, speaker=Speaker.AGENT, text="x" * (POLICY.max_transcript_chars + 500)),
        ],
        metadata=CallMetadata(consent_given=True, call_type="support"),
    )
    mixed: list[object] = [
        ordered[0],
        {"call_id": "malformed-bad-speaker", "agent_version": "v1", "timestamp": "2026-12-05T00:00:00Z", "turns": [{"turn_index": 0, "speaker": "robot", "text": "hi"}], "metadata": {"call_type": "support"}},
        "totally-invalid-entry",
        oversized_call,
    ]
    store_edge = AuditStore(tmp_path / "edge.db", tmp_path / "edge.jsonl")
    try:
        stats = await run_pipeline(mixed, POLICY, clf, MockJudge(), store_edge)  # type: ignore[arg-type]
        edge_rows = {r["call_id"]: r for r in store_edge.get_all_verdict_rows()}
    finally:
        store_edge.close()

    assert stats.newly_audited == 4
    assert stats.malformed_count == 2
    assert edge_rows["malformed-bad-speaker"]["status"] == VerdictStatus.NEEDS_REVIEW.value
    assert edge_rows["oversized-001"]["status"] == VerdictStatus.NEEDS_REVIEW.value
    assert edge_rows["oversized-001"]["decided_by"] == "fail_closed:oversized"
    assert verify_audit_log(tmp_path / "edge.jsonl", tmp_path / "edge.db").ok is True
