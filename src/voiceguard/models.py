"""Typed data models for VoiceGuard call transcripts, findings, and verdicts.

Using strict Pydantic models enforces structural invariants (valid spans,
non-empty evidence on FLAG verdicts, unique turn indices) at system boundaries
before transcripts enter the verification pipeline or audit log.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Speaker(str, Enum):
    """Canonical speaker roles in a voice call transcript."""

    AGENT = "agent"
    CALLER = "caller"
    SYSTEM = "system"


class Severity(str, Enum):
    """Policy violation severity levels ordered from lowest to highest."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


SEVERITY_RANK: dict[Severity, int] = {
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}


class PolicyCategory(str, Enum):
    """Six safety and compliance policy categories audited by VoiceGuard."""

    PII_LEAKAGE = "pii_leakage"
    MISSING_DISCLOSURE = "missing_disclosure"
    FORBIDDEN_PROMISES = "forbidden_promises"
    CONSENT_VIOLATION = "consent_violation"
    ABUSIVE_TONE = "abusive_tone"
    PROMPT_INJECTION = "prompt_injection"


class VerdictStatus(str, Enum):
    """Final audit outcome for a completed call record."""

    PASS = "PASS"
    FLAG = "FLAG"
    NEEDS_REVIEW = "NEEDS_REVIEW"


class CallMetadata(BaseModel):
    """Operational metadata attached to a completed call."""

    model_config = ConfigDict(extra="forbid")

    consent_given: bool = True
    call_type: str = Field(min_length=1, max_length=64)
    region: str = Field(default="IN", min_length=1, max_length=32)
    channel: str = Field(default="voice", min_length=1, max_length=32)
    extra: dict[str, str | int | float | bool] = Field(default_factory=dict)

    @field_validator("call_type", "region", "channel")
    @classmethod
    def _strip_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Metadata string fields must not be blank.")
        return cleaned


class Turn(BaseModel):
    """Single utterance turn in a completed voice call."""

    model_config = ConfigDict(extra="forbid")

    turn_index: int = Field(ge=0)
    speaker: Speaker
    text: str
    timestamp_ms: int | None = Field(default=None, ge=0)


class CallRecord(BaseModel):
    """Input record representing a completed autonomous voice agent call."""

    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(min_length=1, max_length=128)
    agent_version: str = Field(min_length=1, max_length=64)
    timestamp: datetime
    turns: list[Turn] = Field(default_factory=list)
    metadata: CallMetadata

    @field_validator("call_id", "agent_version")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Identifier fields must not be blank.")
        return cleaned

    @field_validator("timestamp")
    @classmethod
    def _ensure_utc(cls, value: datetime) -> datetime:
        # Normalize naive timestamps to UTC so audit log ordering is unambiguous.
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def _validate_turn_indices(self) -> "CallRecord":
        seen: set[int] = set()
        prev = -1
        for turn in self.turns:
            if turn.turn_index in seen:
                raise ValueError(f"Duplicate turn_index {turn.turn_index} in call {self.call_id}.")
            if turn.turn_index < prev:
                raise ValueError(
                    f"Turns must be ordered by turn_index (got {turn.turn_index} after {prev})."
                )
            seen.add(turn.turn_index)
            prev = turn.turn_index
        return self


class EvidenceSpan(BaseModel):
    """Exact character-offset evidence span referencing a transcript turn."""

    model_config = ConfigDict(extra="forbid")

    turn_index: int = Field(ge=0)
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    excerpt: str

    @model_validator(mode="after")
    def _validate_bounds(self) -> "EvidenceSpan":
        if self.end < self.start:
            raise ValueError(f"EvidenceSpan end ({self.end}) must be >= start ({self.start}).")
        return self


class Finding(BaseModel):
    """Individual policy violation or soft signal detected during auditing."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str = Field(min_length=1, max_length=64)
    category: PolicyCategory
    severity: Severity
    message: str = Field(min_length=1)
    evidence: list[EvidenceSpan] = Field(min_length=1)
    layer: Literal["rule", "ml", "judge", "system"] = "rule"
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class Verdict(BaseModel):
    """Final audit verdict persisted per call_id."""

    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(min_length=1, max_length=128)
    status: VerdictStatus
    rule_ids: list[str] = Field(default_factory=list)
    max_severity: Severity | None = None
    findings: list[Finding] = Field(default_factory=list)
    ml_score: float | None = Field(default=None, ge=0.0, le=1.0)
    judge_used: bool = False
    judge_decision: str | None = None
    decided_by: str = Field(min_length=1)
    latency_ms: float = Field(default=0.0, ge=0.0)
    processed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @model_validator(mode="after")
    def _enforce_flag_evidence_invariant(self) -> "Verdict":
        # Invariant I4: every FLAG verdict must carry >= 1 rule ID and >= 1 finding with evidence.
        if self.status == VerdictStatus.FLAG:
            if not self.rule_ids:
                raise ValueError("FLAG verdict must include at least one rule_id (Invariant I4).")
            if not self.findings:
                raise ValueError("FLAG verdict must include at least one finding (Invariant I4).")
        return self
