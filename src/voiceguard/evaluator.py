"""Three-layer call evaluation orchestrator with fail-closed safety guarantees.

Routing invariants:
1. Layer 1 deterministic rules run on every call. If rules decide FLAG or clear PASS,
   Layer 2 and Layer 3 are NEVER invoked.
2. Only calls marked ambiguous by Layer 1 are scored by Layer 2.
3. Only calls in ``[pass_upper_bound, flag_lower_bound)`` escalate to Layer 3.
4. Any unexpected exception or oversized input fails closed to ``NEEDS_REVIEW``.
"""

from __future__ import annotations

import time

from voiceguard.classifier import RiskClassifier
from voiceguard.config import PolicyConfig
from voiceguard.judge import Judge
from voiceguard.models import (
    CallRecord,
    EvidenceSpan,
    Finding,
    PolicyCategory,
    Severity,
    SEVERITY_RANK,
    Speaker,
    Verdict,
    VerdictStatus,
)
from voiceguard.redaction import redact_text
from voiceguard.rules import evaluate_rules


def _fallback_evidence_finding(
    call: CallRecord,
    policy: PolicyConfig,
    *,
    rule_id: str,
    category: PolicyCategory,
    severity: Severity,
    message: str,
    layer: str,
    confidence: float,
) -> Finding:
    """Build a valid Finding with a transcript-grounded EvidenceSpan (Invariant I4)."""
    target_turn = next((t for t in call.turns if t.speaker == Speaker.AGENT and t.text), None)
    if target_turn is None and call.turns:
        target_turn = call.turns[0]

    if target_turn is not None:
        end = len(target_turn.text)
        excerpt = redact_text(target_turn.text, policy.rules.pii_leakage, policy.redaction)
        span = EvidenceSpan(turn_index=target_turn.turn_index, start=0, end=end, excerpt=excerpt)
    else:
        span = EvidenceSpan(turn_index=0, start=0, end=0, excerpt="")

    return Finding(
        rule_id=rule_id,
        category=category,
        severity=severity,
        message=message,
        evidence=[span],
        layer=layer,  # type: ignore[arg-type]
        confidence=confidence,
    )


def _max_severity(findings: list[Finding]) -> Severity | None:
    if not findings:
        return None
    return max((f.severity for f in findings), key=lambda s: SEVERITY_RANK[s])


def evaluate_call(
    call: CallRecord,
    policy: PolicyConfig,
    classifier: RiskClassifier,
    judge: Judge,
) -> Verdict:
    """Evaluate a single ``CallRecord`` through Layer 1 -> Layer 2 -> Layer 3."""
    t0 = time.perf_counter()
    try:
        total_chars = sum(len(t.text) for t in call.turns)
        if total_chars > policy.max_transcript_chars:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return Verdict(
                call_id=call.call_id,
                status=VerdictStatus.NEEDS_REVIEW,
                rule_ids=["VG-SYS-OVERSIZED"],
                max_severity=Severity.MEDIUM,
                findings=[
                    _fallback_evidence_finding(
                        call,
                        policy,
                        rule_id="VG-SYS-OVERSIZED",
                        category=PolicyCategory.PROMPT_INJECTION,
                        severity=Severity.MEDIUM,
                        message=(
                            f"Transcript size ({total_chars} chars) exceeds limit "
                            f"({policy.max_transcript_chars}); failing closed."
                        ),
                        layer="system",
                        confidence=1.0,
                    )
                ],
                decided_by="fail_closed:oversized",
                latency_ms=elapsed_ms,
            )

        # Layer 1: Deterministic rule engine.
        rule_res = evaluate_rules(call, policy)

        if rule_res.decided_flag:
            rule_ids = sorted({f.rule_id for f in rule_res.findings})
            return Verdict(
                call_id=call.call_id,
                status=VerdictStatus.FLAG,
                rule_ids=rule_ids,
                max_severity=rule_res.max_severity,
                findings=rule_res.findings,
                ml_score=None,
                judge_used=False,
                decided_by="layer1_rules",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if not rule_res.is_ambiguous:
            return Verdict(
                call_id=call.call_id,
                status=VerdictStatus.PASS,
                rule_ids=[],
                max_severity=None,
                findings=[],
                ml_score=None,
                judge_used=False,
                decided_by="layer1_rules",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Layer 2: Calibrated ML classifier (ONLY reached on ambiguous calls).
        ml_score = classifier.score_call(call)
        thresholds = policy.classifier_thresholds

        if ml_score < thresholds.pass_upper_bound:
            return Verdict(
                call_id=call.call_id,
                status=VerdictStatus.PASS,
                rule_ids=[],
                max_severity=None,
                findings=rule_res.findings,
                ml_score=ml_score,
                judge_used=False,
                decided_by="layer2_classifier",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if ml_score >= thresholds.flag_lower_bound:
            findings = list(rule_res.findings)
            if not findings:
                findings.append(
                    _fallback_evidence_finding(
                        call,
                        policy,
                        rule_id="VG-ML-001",
                        category=PolicyCategory.FORBIDDEN_PROMISES,
                        severity=Severity.HIGH,
                        message=f"Layer 2 classifier flagged call (score={ml_score:.3f}).",
                        layer="ml",
                        confidence=ml_score,
                    )
                )
            else:
                findings.append(
                    Finding(
                        rule_id="VG-ML-001",
                        category=findings[0].category,
                        severity=Severity.HIGH,
                        message=f"Layer 2 classifier confirmed ambiguous violation (score={ml_score:.3f}).",
                        evidence=findings[0].evidence,
                        layer="ml",
                        confidence=ml_score,
                    )
                )
            rule_ids = sorted({f.rule_id for f in findings})
            return Verdict(
                call_id=call.call_id,
                status=VerdictStatus.FLAG,
                rule_ids=rule_ids,
                max_severity=_max_severity(findings),
                findings=findings,
                ml_score=ml_score,
                judge_used=False,
                decided_by="layer2_classifier",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Layer 3: Escalation judge for [pass_upper_bound, flag_lower_bound).
        judge_verdict = judge.evaluate(call, ml_score, rule_res.findings, policy)
        findings = list(rule_res.findings)
        if judge_verdict.status == VerdictStatus.FLAG and not findings:
            findings.append(
                _fallback_evidence_finding(
                    call,
                    policy,
                    rule_id=judge_verdict.rule_id,
                    category=judge_verdict.category or PolicyCategory.FORBIDDEN_PROMISES,
                    severity=Severity.MEDIUM,
                    message=judge_verdict.reason,
                    layer="judge",
                    confidence=ml_score,
                )
            )
        rule_ids = sorted({f.rule_id for f in findings}) if judge_verdict.status == VerdictStatus.FLAG else []
        return Verdict(
            call_id=call.call_id,
            status=judge_verdict.status,
            rule_ids=rule_ids,
            max_severity=_max_severity(findings) if findings else None,
            findings=findings,
            ml_score=ml_score,
            judge_used=True,
            judge_decision=f"{judge.name}:{judge_verdict.status.value}",
            decided_by="layer3_judge",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
    except Exception as exc:
        # Invariant I6: any checker failure fails closed to NEEDS_REVIEW, never PASS.
        return Verdict(
            call_id=call.call_id,
            status=VerdictStatus.NEEDS_REVIEW,
            rule_ids=["VG-SYS-ERROR"],
            max_severity=Severity.HIGH,
            findings=[
                _fallback_evidence_finding(
                    call,
                    policy,
                    rule_id="VG-SYS-ERROR",
                    category=PolicyCategory.PROMPT_INJECTION,
                    severity=Severity.HIGH,
                    message=f"Checker raised exception ({type(exc).__name__}); failed closed.",
                    layer="system",
                    confidence=1.0,
                )
            ],
            judge_used=False,
            decided_by="fail_closed:exception",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
