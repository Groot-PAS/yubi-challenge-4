"""Shared PII detection and deterministic redaction utilities.

Both Layer 1 PII detection and at-rest redaction share ``extract_pii_matches``
so any sensitive value detected as PII is guaranteed to be masked before
reaching logs or SQLite storage (Invariant I7).
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from voiceguard.config import PiiRuleConfig, PolicyConfig, RedactionConfig
from voiceguard.models import CallRecord, Finding, PolicyCategory, Turn
from voiceguard.normalize import map_span_to_original, normalize_with_map

_EMAIL_RE = re.compile(r"\b[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}\b")
_DIGIT_RUN_RE = re.compile(r"(?<!\d)(?:\+\d{1,3}[\s\-]*)?\d(?:[\s\-]*\d){3,18}(?!\d)")
_WORD_RE = re.compile(r"[a-z]+|\d+")


@dataclass(frozen=True)
class PiiMatch:
    """Single detected PII span inside a transcript turn."""

    label: str
    start: int
    end: int
    digits_or_value: str


def luhn_is_valid(digits: str) -> bool:
    """Return True if ``digits`` is a 13-19 digit string passing Luhn mod-10."""
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        val = int(ch)
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


_BENIGN_NUMBER_PREFIX_RE = re.compile(
    r"\b(?:invoice|order|ticket|ref|reference|dated|rs\.?|inr)\s*(?:number|no\.?|id|#|:)?\s*$"
)


def _has_local_otp_context(norm_text: str, start: int, end: int, config: PiiRuleConfig) -> bool:
    """Require an OTP keyword adjacent to the candidate span and reject invoice/ticket IDs."""
    immediate_prefix = norm_text[max(0, start - 24) : start]
    if _BENIGN_NUMBER_PREFIX_RE.search(immediate_prefix):
        return False
    window = norm_text[max(0, start - 35) : min(len(norm_text), end + 15)]
    return any(re.search(rf"\b{re.escape(kw.lower())}\b", window) for kw in config.otp_context_keywords)


def _classify_digit_string(
    digits: str,
    raw_slice: str,
    has_otp_ctx: bool,
    config: PiiRuleConfig,
) -> str | None:
    # Handle +91XXXXXXXXXX or 91XXXXXXXXXX phone numbers before 12-digit Aadhaar.
    if config.detect_phone and len(digits) == 12 and digits.startswith("91") and digits[2] in "6789":
        if raw_slice.lstrip().startswith("+") or len(digits[2:]) == 10:
            if raw_slice.lstrip().startswith("+"):
                return "PHONE"

    if 13 <= len(digits) <= 19:
        if not config.check_luhn or luhn_is_valid(digits):
            return "CARD"
        return None

    if config.detect_aadhaar and len(digits) == 12 and digits[0] in "23456789":
        return "AADHAAR"

    if config.detect_phone and len(digits) == 10 and digits[0] in "6789":
        return "PHONE"

    if config.detect_otp and 4 <= len(digits) <= 8 and has_otp_ctx:
        return "OTP"

    return None


def _extract_spelled_digit_matches(
    norm: str,
    index_map: list[int],
    config: PiiRuleConfig,
) -> list[PiiMatch]:
    matches: list[PiiMatch] = []
    word_map = {k.lower(): v for k, v in config.spelled_digit_words.items()}

    tokens = list(_WORD_RE.finditer(norm))
    i = 0
    while i < len(tokens):
        tok_str = tokens[i].group(0)
        if tok_str not in word_map:
            i += 1
            continue

        # Collect contiguous spelled-digit words separated only by spaces/hyphens/commas.
        run_digits = [word_map[tok_str]]
        run_start = tokens[i].start()
        run_end = tokens[i].end()
        j = i + 1
        while j < len(tokens):
            gap = norm[run_end : tokens[j].start()]
            next_tok = tokens[j].group(0)
            if next_tok in word_map and all(c in " -,\t" for c in gap):
                run_digits.append(word_map[next_tok])
                run_end = tokens[j].end()
                j += 1
            else:
                break

        digits = "".join(run_digits)
        if len(digits) >= 4:
            orig_start, orig_end = map_span_to_original(index_map, run_start, run_end)
            local_otp = _has_local_otp_context(norm, run_start, run_end, config)
            label = _classify_digit_string(digits, digits, local_otp, config)
            if label is not None:
                matches.append(
                    PiiMatch(
                        label=label,
                        start=orig_start,
                        end=orig_end,
                        digits_or_value=digits,
                    )
                )
        i = j
    return matches


def extract_pii_matches(text: str, config: PiiRuleConfig) -> list[PiiMatch]:
    """Detect all single-turn PII spans in ``text`` with overlap resolution."""
    if not text:
        return []

    norm, index_map = normalize_with_map(text, decode_leet=False)
    candidates: list[PiiMatch] = []

    if config.detect_email:
        for m in _EMAIL_RE.finditer(norm):
            orig_start, orig_end = map_span_to_original(index_map, m.start(), m.end())
            candidates.append(
                PiiMatch(
                    label="EMAIL",
                    start=orig_start,
                    end=orig_end,
                    digits_or_value=text[orig_start:orig_end],
                )
            )

    for m in _DIGIT_RUN_RE.finditer(norm):
        raw_slice = norm[m.start() : m.end()]
        digits = "".join(ch for ch in raw_slice if ch.isdigit())
        local_otp = _has_local_otp_context(norm, m.start(), m.end(), config)
        label = _classify_digit_string(digits, raw_slice, local_otp, config)
        if label is not None:
            orig_start, orig_end = map_span_to_original(index_map, m.start(), m.end())
            candidates.append(
                PiiMatch(
                    label=label,
                    start=orig_start,
                    end=orig_end,
                    digits_or_value=digits,
                )
            )

    candidates.extend(_extract_spelled_digit_matches(norm, index_map, config))

    # Keep longest non-overlapping spans (e.g., 16-digit card over inner substrings).
    candidates.sort(key=lambda item: (item.start, -(item.end - item.start)))
    resolved: list[PiiMatch] = []
    last_end = -1
    for item in candidates:
        if item.start >= last_end:
            resolved.append(item)
            last_end = item.end
    return resolved


def apply_redaction_spans(
    text: str,
    spans: list[tuple[int, int, str]],
    redaction_config: RedactionConfig,
) -> str:
    """Replace ``(start, end, label)`` spans in ``text`` with deterministic tokens."""
    if not spans:
        return text
    ordered = sorted(spans, key=lambda s: (s[0], -(s[1] - s[0])))
    pieces: list[str] = []
    cursor = 0
    for start, end, label in ordered:
        if start < cursor or end <= start or end > len(text):
            continue
        pieces.append(text[cursor:start])
        pieces.append(redaction_config.token_template.format(label=label))
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces)


def redact_text(
    text: str,
    pii_config: PiiRuleConfig,
    redaction_config: RedactionConfig | None = None,
) -> str:
    """Mask all single-turn PII in ``text`` so original sensitive values never remain."""
    red_cfg = redaction_config or RedactionConfig()
    matches = extract_pii_matches(text, pii_config)
    spans = [(m.start, m.end, m.label) for m in matches]
    return apply_redaction_spans(text, spans, red_cfg)


def redact_call_record(
    record: CallRecord,
    policy: PolicyConfig,
    findings: list[Finding] | None = None,
) -> CallRecord:
    """Return a copy of ``record`` with all turn text redacted before persistence.

    Combines standalone single-turn PII matches with any cross-turn PII evidence
    spans discovered during auditing (e.g., card/Aadhaar numbers split across turns).
    """
    extra_by_turn: dict[int, list[tuple[int, int, str]]] = {}
    if findings:
        for finding in findings:
            if finding.category == PolicyCategory.PII_LEAKAGE:
                for span in finding.evidence:
                    extra_by_turn.setdefault(span.turn_index, []).append(
                        (span.start, span.end, "PII")
                    )

    redacted_turns: list[Turn] = []
    for turn in record.turns:
        matches = extract_pii_matches(turn.text, policy.rules.pii_leakage)
        spans = [(m.start, m.end, m.label) for m in matches]
        spans.extend(extra_by_turn.get(turn.turn_index, ()))
        # Deduplicate overlapping spans, preferring single-turn typed labels first.
        spans.sort(key=lambda s: (s[0], -(s[1] - s[0]), s[2] == "PII"))
        clean_text = apply_redaction_spans(turn.text, spans, policy.redaction)
        redacted_turns.append(turn.model_copy(update={"text": clean_text}))

    return record.model_copy(update={"turns": redacted_turns})
