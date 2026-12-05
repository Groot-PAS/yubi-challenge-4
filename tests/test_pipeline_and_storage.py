"""Phase 5 tests: async bounded pipeline, SQLite WAL storage, hash-chained audit log, and verify-log."""

import asyncio
import json
from pathlib import Path
import sqlite3

import pytest

from datagen import Distribution, GeneratorConfig, generate_calls
from voiceguard.classifier import RiskClassifier, train_classifier
from voiceguard.config import DEFAULT_POLICY_PATH, load_policy
from voiceguard.judge import Judge, MockJudge
from voiceguard.models import CallRecord, Finding, VerdictStatus
from voiceguard.pipeline import PipelineConfig, run_pipeline
from voiceguard.storage import AuditStore, verify_audit_log

POLICY = load_policy(DEFAULT_POLICY_PATH)


@pytest.fixture(scope="module")
def shared_clf() -> RiskClassifier:
    clf, _ = train_classifier(POLICY, seed=202601, num_train_calls=3000)
    return clf


async def test_pipeline_processes_2500_calls_wal_and_hash_chain(
    tmp_path: Path, shared_clf: RiskClassifier
) -> None:
    db_path = tmp_path / "vg.db"
    log_path = tmp_path / "audit.jsonl"

    calls = generate_calls(
        GeneratorConfig(seed=31415, num_calls=2500, distribution=Distribution.HELD_OUT)
    )
    store = AuditStore(db_path, log_path)
    try:
        mode_row = sqlite3.connect(str(db_path)).execute("PRAGMA journal_mode;").fetchone()
        assert mode_row is not None and mode_row[0].lower() == "wal"

        stats = await run_pipeline(
            (c.record for c in calls),
            POLICY,
            shared_clf,
            MockJudge(),
            store,
            config=PipelineConfig(workers=4, queue_maxsize=128),
        )
    finally:
        store.close()

    assert stats.total_ingested == 2500
    assert stats.newly_audited == 2500
    assert stats.duplicates_skipped == 0
    assert stats.max_queue_depth <= 128

    verify = verify_audit_log(log_path, db_path)
    assert verify.ok is True
    assert verify.total_records == 2500


async def test_duplicate_delivery_and_tamper_detection(
    tmp_path: Path, shared_clf: RiskClassifier
) -> None:
    db_path = tmp_path / "dup.db"
    log_path = tmp_path / "dup.jsonl"
    sample = generate_calls(GeneratorConfig(seed=11, num_calls=10, distribution=Distribution.HELD_OUT))
    records = [c.record for c in sample]
    # Deliver every record twice
    stream = records + records

    store = AuditStore(db_path, log_path)
    try:
        stats = await run_pipeline(stream, POLICY, shared_clf, MockJudge(), store)
        assert store.count_verdicts() == 10
    finally:
        store.close()

    assert stats.total_ingested == 20
    assert stats.newly_audited == 10
    assert stats.duplicates_skipped == 10
    assert verify_audit_log(log_path, db_path).ok is True

    original_lines = log_path.read_text(encoding="utf-8").splitlines()

    # 1) Modify payload of line 3
    tampered_mod = tmp_path / "mod.jsonl"
    mod_lines = list(original_lines)
    obj = json.loads(mod_lines[3])
    obj["payload"]["status"] = "PASS" if obj["payload"]["status"] != "PASS" else "FLAG"
    mod_lines[3] = json.dumps(obj)
    tampered_mod.write_text("\n".join(mod_lines) + "\n", encoding="utf-8")
    assert verify_audit_log(tampered_mod, db_path).ok is False

    # 2) Delete middle line
    tampered_del_mid = tmp_path / "del_mid.jsonl"
    tampered_del_mid.write_text(
        "\n".join(original_lines[:4] + original_lines[5:]) + "\n", encoding="utf-8"
    )
    assert verify_audit_log(tampered_del_mid, db_path).ok is False

    # 3) Tail truncation (delete last line) caught via DB parity
    tampered_del_last = tmp_path / "del_last.jsonl"
    tampered_del_last.write_text("\n".join(original_lines[:-1]) + "\n", encoding="utf-8")
    assert verify_audit_log(tampered_del_last, db_path).ok is False

    # 4) Reorder two lines
    tampered_reorder = tmp_path / "reorder.jsonl"
    reordered = list(original_lines)
    reordered[1], reordered[2] = reordered[2], reordered[1]
    tampered_reorder.write_text("\n".join(reordered) + "\n", encoding="utf-8")
    assert verify_audit_log(tampered_reorder, db_path).ok is False


async def test_slow_consumer_backpressure_and_malformed_record(
    tmp_path: Path, shared_clf: RiskClassifier
) -> None:
    db_path = tmp_path / "bp.db"
    log_path = tmp_path / "bp.jsonl"
    sample = generate_calls(GeneratorConfig(seed=99, num_calls=40, distribution=Distribution.HELD_OUT))
    stream: list[object] = [c.record for c in sample]
    stream.append({"call_id": "bad-001", "turns": "not-a-list"})

    async def slow_hook(_verdict) -> None:
        await asyncio.sleep(0.002)

    store = AuditStore(db_path, log_path)
    try:
        stats = await run_pipeline(
            stream,  # type: ignore[arg-type]
            POLICY,
            shared_clf,
            MockJudge(),
            store,
            config=PipelineConfig(workers=2, queue_maxsize=8),
            post_persist_hook=slow_hook,
        )
        rows = store.get_all_verdict_rows()
    finally:
        store.close()

    assert stats.max_queue_depth <= 8
    assert stats.newly_audited == 41
    assert stats.malformed_count == 1
    bad_row = next(r for r in rows if r["call_id"] == "bad-001")
    assert bad_row["status"] == VerdictStatus.NEEDS_REVIEW.value


async def test_crash_recovery_reconciles_jsonl_from_sqlite(
    tmp_path: Path, shared_clf: RiskClassifier
) -> None:
    db_path = tmp_path / "crash.db"
    log_path = tmp_path / "crash.jsonl"
    sample = generate_calls(GeneratorConfig(seed=55, num_calls=15, distribution=Distribution.HELD_OUT))

    store1 = AuditStore(db_path, log_path)
    await run_pipeline([c.record for c in sample[:7]], POLICY, shared_clf, MockJudge(), store1)
    store1.close()

    # Simulate crash that truncated trailing JSONL lines after SQLite commit.
    lines = log_path.read_text(encoding="utf-8").splitlines()
    log_path.write_text("\n".join(lines[:4]) + "\n", encoding="utf-8")

    # Restart store + replay full stream (0..14)
    store2 = AuditStore(db_path, log_path)
    try:
        stats = await run_pipeline(
            [c.record for c in sample], POLICY, shared_clf, MockJudge(), store2
        )
    finally:
        store2.close()

    assert stats.newly_audited == 8
    assert stats.duplicates_skipped == 7
    res = verify_audit_log(log_path, db_path)
    assert res.ok is True
    assert res.total_records == 15
