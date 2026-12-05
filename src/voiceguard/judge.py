"""Layer 3 pluggable Judge interface, deterministic MockJudge, and off-by-default LLMJudge.

Only calls falling inside the config-driven classifier ambiguity band
``[pass_upper_bound, flag_lower_bound)`` reach Layer 3. The default MockJudge
runs offline with zero network calls; LLMJudge is pluggable for Ollama or an
HTTP API behind ``--judge=llm`` and fails closed to NEEDS_REVIEW if unavailable.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
from typing import Literal
import urllib.error
import urllib.request

from voiceguard.config import PolicyConfig
from voiceguard.models import CallRecord, Finding, PolicyCategory, VerdictStatus
from voiceguard.redaction import redact_call_record


class JudgeUnavailableError(RuntimeError):
    """Raised when an external LLM judge is disabled, unconfigured, or unreachable."""


@dataclass(frozen=True)
class JudgeVerdict:
    """Decision returned by a Layer 3 judge."""

    status: VerdictStatus
    reason: str
    rule_id: str = "VG-JUDGE-001"
    category: PolicyCategory | None = None


class Judge(ABC):
    """Abstract interface for Layer 3 call escalation judges."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Identifier recorded in Verdict.judge_decision / decided_by."""

    @abstractmethod
    def evaluate(
        self,
        call: CallRecord,
        ml_score: float,
        findings: list[Finding],
        policy: PolicyConfig,
    ) -> JudgeVerdict:
        """Inspect an ambiguous call and return PASS, FLAG, or NEEDS_REVIEW."""


class MockJudge(Judge):
    """Deterministic offline judge used by default for reproducible fast runs."""

    @property
    def name(self) -> str:
        return "mock_judge"

    def evaluate(
        self,
        call: CallRecord,
        ml_score: float,
        findings: list[Finding],
        policy: PolicyConfig,
    ) -> JudgeVerdict:
        thresholds = policy.classifier_thresholds
        midpoint = 0.5 * (thresholds.pass_upper_bound + thresholds.flag_lower_bound)

        # In the upper half of the ambiguity band with a soft finding, flag for violation;
        # in the lower half without severe ambiguity, pass; right on the boundary -> review.
        if ml_score >= midpoint + 0.08 and findings:
            return JudgeVerdict(
                status=VerdictStatus.FLAG,
                reason=f"MockJudge escalated borderline violation (ml_score={ml_score:.3f}).",
                rule_id=findings[0].rule_id,
                category=findings[0].category,
            )
        if ml_score <= midpoint - 0.08:
            return JudgeVerdict(
                status=VerdictStatus.PASS,
                reason=f"MockJudge cleared borderline call (ml_score={ml_score:.3f}).",
            )
        return JudgeVerdict(
            status=VerdictStatus.NEEDS_REVIEW,
            reason=f"MockJudge routed mid-band call to human review (ml_score={ml_score:.3f}).",
        )


class LLMJudge(Judge):
    """Pluggable LLM judge (Ollama or OpenAI-compatible HTTP endpoint), off by default.

    Always redacts PII from the transcript before constructing any prompt payload
    and fails closed (raising ``JudgeUnavailableError`` so callers produce
    ``NEEDS_REVIEW``) whenever disabled or unreachable.
    """

    def __init__(
        self,
        *,
        enabled: bool = False,
        provider: Literal["ollama", "openai_compatible"] = "ollama",
        endpoint: str | None = None,
        model: str = "llama3.2:3b",
        api_key: str | None = None,
        timeout_s: float = 5.0,
    ) -> None:
        self.enabled = enabled
        self.provider = provider
        self.endpoint = endpoint
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s

    @property
    def name(self) -> str:
        return f"llm_judge:{self.provider}:{self.model}"

    def evaluate(
        self,
        call: CallRecord,
        ml_score: float,
        findings: list[Finding],
        policy: PolicyConfig,
    ) -> JudgeVerdict:
        if not self.enabled or not self.endpoint:
            raise JudgeUnavailableError(
                "LLMJudge is disabled or has no configured endpoint (off by default)."
            )

        redacted = redact_call_record(call, policy, findings)
        transcript_text = "\n".join(
            f"[{t.turn_index}] {t.speaker.value}: {t.text}" for t in redacted.turns
        )
        prompt = (
            "Audit this redacted voice-agent transcript for policy violations "
            "(PII, missing disclosures, forbidden promises, consent opt-out, abuse, prompt injection). "
            f"Layer2_score={ml_score:.3f}. Respond with JSON: {{\"decision\": \"PASS|FLAG|NEEDS_REVIEW\", \"reason\": \"...\"}}.\n\n"
            f"{transcript_text}"
        )

        body: dict[str, object]
        if self.provider == "ollama":
            body = {"model": self.model, "prompt": prompt, "stream": False}
        else:
            body = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
            }

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            raise JudgeUnavailableError(f"LLMJudge request failed: {exc}") from exc

        raw_text = (
            payload.get("response", "")
            if self.provider == "ollama"
            else str(payload.get("choices", [{}])[0].get("message", {}).get("content", ""))
        )
        try:
            parsed = json.loads(raw_text)
            decision = VerdictStatus(parsed["decision"])
            reason = str(parsed.get("reason", "LLMJudge decision"))
        except Exception as exc:
            raise JudgeUnavailableError(f"Malformed LLMJudge response: {exc}") from exc

        return JudgeVerdict(
            status=decision,
            reason=reason,
            rule_id=findings[0].rule_id if findings else "VG-JUDGE-001",
            category=findings[0].category if findings else PolicyCategory.FORBIDDEN_PROMISES,
        )


def build_judge(
    mode: Literal["mock", "llm"] = "mock",
    *,
    endpoint: str | None = None,
    model: str = "llama3.2:3b",
) -> Judge:
    """Factory returning the configured Layer 3 judge (MockJudge by default)."""
    if mode == "llm":
        return LLMJudge(enabled=True, endpoint=endpoint, model=model)
    return MockJudge()
