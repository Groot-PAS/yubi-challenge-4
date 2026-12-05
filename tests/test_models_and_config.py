"""Phase 1 tests: typed data models and strict YAML policy loader."""

from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError
import pytest

from voiceguard.config import DEFAULT_POLICY_PATH, PolicyConfigError, load_policy
from voiceguard.models import (
    CallMetadata,
    CallRecord,
    EvidenceSpan,
    Finding,
    PolicyCategory,
    Severity,
    Speaker,
    Turn,
    Verdict,
    VerdictStatus,
)


def test_call_record_valid_and_utc_normalization() -> None:
    record = CallRecord(
        call_id="call-001",
        agent_version="v1.2.0",
        timestamp=datetime(2026, 12, 5, 10, 0, 0),
        turns=[
            Turn(turn_index=0, speaker=Speaker.AGENT, text="Hello, this call is recorded."),
            Turn(turn_index=1, speaker=Speaker.CALLER, text="Okay, thanks."),
        ],
        metadata=CallMetadata(consent_given=True, call_type="support"),
    )
    assert record.timestamp.tzinfo == timezone.utc
    assert len(record.turns) == 2


def test_call_record_rejects_duplicate_and_unordered_turns() -> None:
    meta = CallMetadata(consent_given=True, call_type="support")
    ts = datetime(2026, 12, 5, 10, 0, 0, tzinfo=timezone.utc)

    with pytest.raises(ValidationError, match="Duplicate turn_index"):
        CallRecord(
            call_id="call-dup",
            agent_version="v1",
            timestamp=ts,
            turns=[
                Turn(turn_index=0, speaker=Speaker.AGENT, text="Hi"),
                Turn(turn_index=0, speaker=Speaker.CALLER, text="Hi"),
            ],
            metadata=meta,
        )

    with pytest.raises(ValidationError, match="ordered by turn_index"):
        CallRecord(
            call_id="call-ooo",
            agent_version="v1",
            timestamp=ts,
            turns=[
                Turn(turn_index=2, speaker=Speaker.AGENT, text="Hi"),
                Turn(turn_index=1, speaker=Speaker.CALLER, text="Hi"),
            ],
            metadata=meta,
        )


def test_evidence_span_and_flag_verdict_invariant() -> None:
    with pytest.raises(ValidationError, match="must be >= start"):
        EvidenceSpan(turn_index=0, start=10, end=5, excerpt="bad")

    with pytest.raises(ValidationError, match="at least one rule_id"):
        Verdict(
            call_id="call-flag-bad",
            status=VerdictStatus.FLAG,
            rule_ids=[],
            findings=[],
            decided_by="layer1_rules",
        )

    finding = Finding(
        rule_id="VG-PII-001",
        category=PolicyCategory.PII_LEAKAGE,
        severity=Severity.CRITICAL,
        message="Card leaked",
        evidence=[EvidenceSpan(turn_index=0, start=0, end=10, excerpt="[REDACTED:CARD]")],
    )
    ok = Verdict(
        call_id="call-flag-ok",
        status=VerdictStatus.FLAG,
        rule_ids=["VG-PII-001"],
        max_severity=Severity.CRITICAL,
        findings=[finding],
        decided_by="layer1_rules",
    )
    assert ok.status == VerdictStatus.FLAG


def test_load_default_policy_succeeds() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    assert policy.version == "1.0"
    assert policy.classifier_thresholds.pass_upper_bound < policy.classifier_thresholds.flag_lower_bound
    assert len(policy.rules.all_rule_ids()) == 6


def test_load_policy_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(PolicyConfigError, match="does not exist"):
        load_policy(tmp_path / "missing.yaml")


def test_load_policy_rejects_malformed_yaml(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("version: [unclosed", encoding="utf-8")
    with pytest.raises(PolicyConfigError, match="Invalid YAML syntax"):
        load_policy(bad)


def test_load_policy_rejects_non_mapping_root(tmp_path: Path) -> None:
    bad = tmp_path / "list.yaml"
    bad.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(PolicyConfigError, match="must be a YAML mapping"):
        load_policy(bad)


def test_load_policy_rejects_unknown_field_and_bad_regex_and_bad_thresholds(tmp_path: Path) -> None:
    base_text = DEFAULT_POLICY_PATH.read_text(encoding="utf-8")

    # 1) Unknown key (typo)
    unknown_field = tmp_path / "unknown.yaml"
    unknown_field.write_text(base_text + "\nunknown_top_key: 123\n", encoding="utf-8")
    with pytest.raises(PolicyConfigError, match="Extra inputs are not permitted"):
        load_policy(unknown_field)

    # 2) Invalid regex
    bad_regex = tmp_path / "bad_regex.yaml"
    bad_regex.write_text(base_text.replace("\\\\bshut up\\\\b", "[unclosed("), encoding="utf-8")
    with pytest.raises(PolicyConfigError, match="invalid regex"):
        load_policy(bad_regex)

    # 3) Inverted classifier thresholds
    bad_thresh = tmp_path / "bad_thresh.yaml"
    bad_thresh.write_text(
        base_text.replace("pass_upper_bound: 0.35", "pass_upper_bound: 0.85"),
        encoding="utf-8",
    )
    with pytest.raises(PolicyConfigError, match="strictly less than"):
        load_policy(bad_thresh)

    # 4) Duplicate rule_id
    dup_id = tmp_path / "dup_id.yaml"
    dup_id.write_text(
        base_text.replace('rule_id: "VG-TONE-001"', 'rule_id: "VG-PII-001"'),
        encoding="utf-8",
    )
    with pytest.raises(PolicyConfigError, match="Duplicate rule_id"):
        load_policy(dup_id)
