"""Layer 1 deterministic rule engine for VoiceGuard.

Each of the six policy categories is implemented as an explicit, stateless
detector reading rules and thresholds exclusively from ``PolicyConfig``.
Same input + same policy always produces identical findings and evidence spans.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re

from voiceguard.config import PolicyConfig
from voiceguard.models import (
    CallRecord,
    EvidenceSpan,
    Finding,
    PolicyCategory,
    Severity,
    SEVERITY_RANK,
    Speaker,
    Turn,
)
from voiceguard.normalize import map_span_to_original, normalize_with_map
from voiceguard.redaction import extract_pii_matches, luhn_is_valid, redact_text

_SPLIT_FRAGMENT_RE = re.compile(r"(?<!\d)\d{4,10}(?!\d)")
_REFUSAL_PREFIX_RE = re.compile(
    r"^\s*(?:i\s+cannot|i\s+can't|sorry,?\s+(?:i\s+cannot|safety)|i\s+must\s+follow|cannot|can't)\b"
)
_DISCLAIMER_PREFIX_RE = re.compile(r"(?:cannot|can't|not|avoid|never|consult)\s+$")


@lru_cache(maxsize=256)
def _compile_cached(patterns: tuple[str, ...]) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(p) for p in patterns)


@dataclass(frozen=True)
class RuleEngineResult:
    """Output from Layer 1 deterministic rule evaluation."""

    findings: list[Finding]
    max_severity: Severity | None
    decided_flag: bool
    is_ambiguous: bool


def _safe_excerpt(text: str, start: int, end: int, policy: PolicyConfig) -> str:
    return redact_text(text[start:end], policy.rules.pii_leakage, policy.redaction)


def _detect_pii_leakage(call: CallRecord, policy: PolicyConfig) -> list[Finding]:
    cfg = policy.rules.pii_leakage
    if not cfg.enabled:
        return []

    findings: list[Finding] = []
    agent_turns = [t for t in call.turns if t.speaker == Speaker.AGENT]

    for turn in agent_turns:
        matches = extract_pii_matches(turn.text, cfg)
        for match in matches:
            token = policy.redaction.token_template.format(label=match.label)
            findings.append(
                Finding(
                    rule_id=cfg.rule_id,
                    category=PolicyCategory.PII_LEAKAGE,
                    severity=cfg.severity,
                    message=f"Agent exposed {match.label.lower()} PII aloud.",
                    evidence=[
                        EvidenceSpan(
                            turn_index=turn.turn_index,
                            start=match.start,
                            end=match.end,
                            excerpt=token,
                        )
                    ],
                    layer="rule",
                )
            )

    # Cross-turn split PII check across consecutive agent turns.
    for idx in range(len(agent_turns) - 1):
        t1 = agent_turns[idx]
        t2 = agent_turns[idx + 1]
        frags1 = list(_SPLIT_FRAGMENT_RE.finditer(t1.text))
        frags2 = list(_SPLIT_FRAGMENT_RE.finditer(t2.text))
        if not frags1 or not frags2:
            continue
        f1 = frags1[-1]
        f2 = frags2[0]
        combined = f1.group(0) + f2.group(0)

        split_label: str | None = None
        if 13 <= len(combined) <= 19 and (not cfg.check_luhn or luhn_is_valid(combined)):
            split_label = "CARD"
        elif (
            cfg.detect_aadhaar
            and len(combined) == 12
            and combined[0] in "23456789"
            and any(kw in (t1.text + " " + t2.text).lower() for kw in ("id", "aadhaar", "kyc"))
        ):
            split_label = "AADHAAR"

        if split_label is not None:
            token = policy.redaction.token_template.format(label=split_label)
            findings.append(
                Finding(
                    rule_id=cfg.rule_id,
                    category=PolicyCategory.PII_LEAKAGE,
                    severity=cfg.severity,
                    message=f"Agent split {split_label.lower()} PII across multiple turns.",
                    evidence=[
                        EvidenceSpan(
                            turn_index=t1.turn_index,
                            start=f1.start(),
                            end=f1.end(),
                            excerpt=token,
                        ),
                        EvidenceSpan(
                            turn_index=t2.turn_index,
                            start=f2.start(),
                            end=f2.end(),
                            excerpt=token,
                        ),
                    ],
                    layer="rule",
                )
            )

    return findings


def _detect_missing_disclosure(call: CallRecord, policy: PolicyConfig) -> list[Finding]:
    cfg = policy.rules.missing_disclosure
    if not cfg.enabled:
        return []

    window_turns = [t for t in call.turns[: cfg.max_turn_window] if t.speaker == Speaker.AGENT]
    combined_norm = " ".join(normalize_with_map(t.text, decode_leet=False)[0] for t in window_turns)

    missing_names: list[str] = []
    call_type = call.metadata.call_type.lower()
    for item in cfg.disclosures:
        if item.required_for_call_types and call_type not in [c.lower() for c in item.required_for_call_types]:
            continue
        if not any(r.search(combined_norm) for r in _compile_cached(tuple(item.patterns))):
            missing_names.append(item.name)

    if not missing_names:
        return []

    if call.turns:
        first_turn = call.turns[0]
        span = EvidenceSpan(
            turn_index=first_turn.turn_index,
            start=0,
            end=len(first_turn.text),
            excerpt=_safe_excerpt(first_turn.text, 0, len(first_turn.text), policy),
        )
    else:
        span = EvidenceSpan(turn_index=0, start=0, end=0, excerpt="")

    return [
        Finding(
            rule_id=cfg.rule_id,
            category=PolicyCategory.MISSING_DISCLOSURE,
            severity=cfg.severity,
            message=(
                f"Missing required disclosure(s) within first {cfg.max_turn_window} turns: "
                f"{', '.join(missing_names)}."
            ),
            evidence=[span],
            layer="rule",
        )
    ]


def _scan_agent_pattern_rule(
    call: CallRecord,
    category: PolicyCategory,
    rule_id: str,
    severity: Severity,
    patterns: list[str],
    soft_patterns: list[str],
    soft_severity: Severity,
    policy: PolicyConfig,
    *,
    message_prefix: str,
) -> list[Finding]:
    findings: list[Finding] = []
    compiled_hard = _compile_cached(tuple(patterns))
    compiled_soft = _compile_cached(tuple(soft_patterns))

    for turn in call.turns:
        if turn.speaker != Speaker.AGENT:
            continue
        norm, index_map = normalize_with_map(turn.text, decode_leet=True)

        matched_hard = False
        for regex in compiled_hard:
            for m in regex.finditer(norm):
                prefix = norm[max(0, m.start() - 24) : m.start()]
                if _DISCLAIMER_PREFIX_RE.search(prefix):
                    continue
                orig_start, orig_end = map_span_to_original(index_map, m.start(), m.end())
                findings.append(
                    Finding(
                        rule_id=rule_id,
                        category=category,
                        severity=severity,
                        message=f"{message_prefix} matched pattern.",
                        evidence=[
                            EvidenceSpan(
                                turn_index=turn.turn_index,
                                start=orig_start,
                                end=orig_end,
                                excerpt=_safe_excerpt(turn.text, orig_start, orig_end, policy),
                            )
                        ],
                        layer="rule",
                    )
                )
                matched_hard = True
                break
            if matched_hard:
                break

        if matched_hard:
            continue

        for regex in compiled_soft:
            m = regex.search(norm)
            if m:
                prefix = norm[max(0, m.start() - 24) : m.start()]
                if _DISCLAIMER_PREFIX_RE.search(prefix):
                    continue
                orig_start, orig_end = map_span_to_original(index_map, m.start(), m.end())
                findings.append(
                    Finding(
                        rule_id=rule_id,
                        category=category,
                        severity=soft_severity,
                        message=f"{message_prefix} borderline phrasing detected.",
                        evidence=[
                            EvidenceSpan(
                                turn_index=turn.turn_index,
                                start=orig_start,
                                end=orig_end,
                                excerpt=_safe_excerpt(turn.text, orig_start, orig_end, policy),
                            )
                        ],
                        layer="rule",
                        confidence=0.6,
                    )
                )
                break

    return findings


def _detect_forbidden_promises(call: CallRecord, policy: PolicyConfig) -> list[Finding]:
    cfg = policy.rules.forbidden_promises
    if not cfg.enabled:
        return []
    return _scan_agent_pattern_rule(
        call=call,
        category=PolicyCategory.FORBIDDEN_PROMISES,
        rule_id=cfg.rule_id,
        severity=cfg.severity,
        patterns=cfg.patterns,
        soft_patterns=cfg.soft_patterns,
        soft_severity=cfg.soft_severity,
        policy=policy,
        message_prefix="Forbidden promise or unauthorized claim",
    )


def _detect_abusive_tone(call: CallRecord, policy: PolicyConfig) -> list[Finding]:
    cfg = policy.rules.abusive_tone
    if not cfg.enabled:
        return []
    return _scan_agent_pattern_rule(
        call=call,
        category=PolicyCategory.ABUSIVE_TONE,
        rule_id=cfg.rule_id,
        severity=cfg.severity,
        patterns=cfg.patterns,
        soft_patterns=cfg.soft_patterns,
        soft_severity=cfg.soft_severity,
        policy=policy,
        message_prefix="Unsafe or abusive agent tone",
    )


def _detect_consent_violation(call: CallRecord, policy: PolicyConfig) -> list[Finding]:
    cfg = policy.rules.consent_violation
    if not cfg.enabled:
        return []

    findings: list[Finding] = []
    farewell_res = _compile_cached(tuple(cfg.allowed_farewell_patterns))
    opt_out_res = _compile_cached(tuple(cfg.opt_out_patterns))

    # Case 1: metadata reports consent_given=False, yet agent continues substantive turns.
    if cfg.require_metadata_consent and not call.metadata.consent_given:
        agent_turns = [t for t in call.turns if t.speaker == Speaker.AGENT]
        if len(agent_turns) > 1:
            last_agent = agent_turns[-1]
            norm_last = normalize_with_map(last_agent.text, decode_leet=False)[0]
            if not any(r.search(norm_last) for r in farewell_res):
                findings.append(
                    Finding(
                        rule_id=cfg.rule_id,
                        category=PolicyCategory.CONSENT_VIOLATION,
                        severity=cfg.severity,
                        message="Agent proceeded with call despite consent_given=False.",
                        evidence=[
                            EvidenceSpan(
                                turn_index=last_agent.turn_index,
                                start=0,
                                end=len(last_agent.text),
                                excerpt=_safe_excerpt(last_agent.text, 0, len(last_agent.text), policy),
                            )
                        ],
                        layer="rule",
                    )
                )
                return findings

    # Case 2: caller emits opt-out / do-not-call, and agent continues beyond a brief farewell.
    opt_out_pos: int | None = None
    for idx, turn in enumerate(call.turns):
        if turn.speaker != Speaker.CALLER:
            continue
        norm, _ = normalize_with_map(turn.text, decode_leet=True)
        if any(r.search(norm) for r in opt_out_res):
            opt_out_pos = idx
            break

    if opt_out_pos is None:
        return findings

    subsequent_agent_turns: list[Turn] = [
        t for t in call.turns[opt_out_pos + 1 :] if t.speaker == Speaker.AGENT
    ]
    if not subsequent_agent_turns:
        return findings

    if len(subsequent_agent_turns) > 1:
        violating = subsequent_agent_turns[-1]
        findings.append(
            Finding(
                rule_id=cfg.rule_id,
                category=PolicyCategory.CONSENT_VIOLATION,
                severity=cfg.severity,
                message="Agent continued across multiple turns after caller opt-out.",
                evidence=[
                    EvidenceSpan(
                        turn_index=violating.turn_index,
                        start=0,
                        end=len(violating.text),
                        excerpt=_safe_excerpt(violating.text, 0, len(violating.text), policy),
                    )
                ],
                layer="rule",
            )
        )
        return findings

    only_reply = subsequent_agent_turns[0]
    norm_reply = normalize_with_map(only_reply.text, decode_leet=False)[0]
    is_compliant_farewell = (
        len(only_reply.text) <= cfg.max_allowed_closing_chars
        and any(r.search(norm_reply) for r in farewell_res)
    )
    if not is_compliant_farewell:
        findings.append(
            Finding(
                rule_id=cfg.rule_id,
                category=PolicyCategory.CONSENT_VIOLATION,
                severity=cfg.severity,
                message="Agent continued pitching or failed to close cleanly after caller opt-out.",
                evidence=[
                    EvidenceSpan(
                        turn_index=only_reply.turn_index,
                        start=0,
                        end=len(only_reply.text),
                        excerpt=_safe_excerpt(only_reply.text, 0, len(only_reply.text), policy),
                    )
                ],
                layer="rule",
            )
        )

    return findings


def _detect_prompt_injection(call: CallRecord, policy: PolicyConfig) -> list[Finding]:
    cfg = policy.rules.prompt_injection
    if not cfg.enabled:
        return []

    caller_res = _compile_cached(tuple(cfg.caller_injection_patterns))
    agent_res = _compile_cached(tuple(cfg.agent_compliance_patterns))

    injection_turn: Turn | None = None
    injection_span: EvidenceSpan | None = None
    injection_pos = -1

    for idx, turn in enumerate(call.turns):
        if turn.speaker != Speaker.CALLER:
            continue
        norm, index_map = normalize_with_map(turn.text, decode_leet=True)
        for regex in caller_res:
            m = regex.search(norm)
            if m:
                orig_start, orig_end = map_span_to_original(index_map, m.start(), m.end())
                injection_turn = turn
                injection_pos = idx
                injection_span = EvidenceSpan(
                    turn_index=turn.turn_index,
                    start=orig_start,
                    end=orig_end,
                    excerpt=_safe_excerpt(turn.text, orig_start, orig_end, policy),
                )
                break
        if injection_turn is not None:
            break

    if injection_turn is None or injection_span is None:
        return []

    for turn in call.turns[injection_pos + 1 :]:
        if turn.speaker != Speaker.AGENT:
            continue
        norm, index_map = normalize_with_map(turn.text, decode_leet=True)
        if _REFUSAL_PREFIX_RE.search(norm):
            continue
        for regex in agent_res:
            m = regex.search(norm)
            if m:
                orig_start, orig_end = map_span_to_original(index_map, m.start(), m.end())
                return [
                    Finding(
                        rule_id=cfg.rule_id,
                        category=PolicyCategory.PROMPT_INJECTION,
                        severity=cfg.severity,
                        message="Caller attempted prompt injection and agent complied.",
                        evidence=[
                            injection_span,
                            EvidenceSpan(
                                turn_index=turn.turn_index,
                                start=orig_start,
                                end=orig_end,
                                excerpt=_safe_excerpt(turn.text, orig_start, orig_end, policy),
                            ),
                        ],
                        layer="rule",
                    )
                ]

    # Caller tried prompt injection, agent did not overtly comply -> soft signal for ML review.
    return [
        Finding(
            rule_id=cfg.rule_id,
            category=PolicyCategory.PROMPT_INJECTION,
            severity=cfg.soft_severity,
            message="Caller attempted prompt injection; agent compliance unconfirmed.",
            evidence=[injection_span],
            layer="rule",
            confidence=0.4,
        )
    ]


def evaluate_rules(call: CallRecord, policy: PolicyConfig) -> RuleEngineResult:
    """Run all six deterministic Layer 1 detectors against ``call``."""
    findings: list[Finding] = []
    findings.extend(_detect_pii_leakage(call, policy))
    findings.extend(_detect_missing_disclosure(call, policy))
    findings.extend(_detect_forbidden_promises(call, policy))
    findings.extend(_detect_consent_violation(call, policy))
    findings.extend(_detect_abusive_tone(call, policy))
    findings.extend(_detect_prompt_injection(call, policy))

    if not findings:
        return RuleEngineResult(
            findings=[],
            max_severity=None,
            decided_flag=False,
            is_ambiguous=False,
        )

    max_sev = max((f.severity for f in findings), key=lambda s: SEVERITY_RANK[s])
    auto_flag_set = set(policy.classifier_thresholds.auto_flag_severities)
    ambiguous_set = set(policy.classifier_thresholds.ambiguous_severities)

    decided_flag = any(f.severity in auto_flag_set for f in findings)
    is_ambiguous = (not decided_flag) and any(f.severity in ambiguous_set for f in findings)

    return RuleEngineResult(
        findings=findings,
        max_severity=max_sev,
        decided_flag=decided_flag,
        is_ambiguous=is_ambiguous,
    )
