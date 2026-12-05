"""Policy YAML schema and strict loader for VoiceGuard.

All policy rules, severity mappings, redaction behavior, and classifier
ambiguity thresholds live in YAML configuration rather than code so policies
can be audited and updated without modifying detector logic.
"""

from __future__ import annotations

from pathlib import Path
import re

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
import yaml

from voiceguard.models import PolicyCategory, Severity


class PolicyConfigError(ValueError):
    """Raised when a policy YAML file cannot be read, parsed, or validated."""


def _compile_patterns(patterns: list[str], context: str) -> list[str]:
    for pat in patterns:
        if not pat.strip():
            raise ValueError(f"{context}: regex pattern must not be blank.")
        try:
            re.compile(pat)
        except re.error as exc:
            raise ValueError(f"{context}: invalid regex {pat!r}: {exc}") from exc
    return patterns


class ClassifierThresholds(BaseModel):
    """Config-driven thresholds controlling Layer 1 -> Layer 2 -> Layer 3 routing."""

    model_config = ConfigDict(extra="forbid")

    auto_flag_severities: list[Severity] = Field(
        default_factory=lambda: [Severity.HIGH, Severity.CRITICAL],
        min_length=1,
    )
    ambiguous_severities: list[Severity] = Field(
        default_factory=lambda: [Severity.LOW, Severity.MEDIUM],
    )
    pass_upper_bound: float = Field(default=0.35, ge=0.0, le=1.0)
    flag_lower_bound: float = Field(default=0.75, ge=0.0, le=1.0)
    score_clean_short_calls_below_turns: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _validate_band(self) -> "ClassifierThresholds":
        if self.pass_upper_bound >= self.flag_lower_bound:
            raise ValueError(
                f"pass_upper_bound ({self.pass_upper_bound}) must be strictly less than "
                f"flag_lower_bound ({self.flag_lower_bound})."
            )
        overlap = set(self.auto_flag_severities) & set(self.ambiguous_severities)
        if overlap:
            raise ValueError(
                f"Severities cannot be both auto-flag and ambiguous: {sorted(s.value for s in overlap)}"
            )
        return self


class RedactionConfig(BaseModel):
    """Configuration for deterministic PII masking before storage/logging."""

    model_config = ConfigDict(extra="forbid")

    token_template: str = Field(default="[REDACTED:{label}]", min_length=1)

    @field_validator("token_template")
    @classmethod
    def _validate_template(cls, value: str) -> str:
        if "{label}" not in value:
            raise ValueError("redaction.token_template must contain '{label}'.")
        return value


class PiiRuleConfig(BaseModel):
    """Configuration for PII leakage detection (Layer 1)."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str = Field(min_length=1)
    enabled: bool = True
    severity: Severity = Severity.CRITICAL
    check_luhn: bool = True
    detect_aadhaar: bool = True
    detect_phone: bool = True
    detect_email: bool = True
    detect_otp: bool = True
    otp_context_keywords: list[str] = Field(min_length=1)
    spelled_digit_words: dict[str, str] = Field(min_length=10)


class DisclosureItemConfig(BaseModel):
    """Single mandatory disclosure requirement within the opening turns."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    patterns: list[str] = Field(min_length=1)
    required_for_call_types: list[str] = Field(default_factory=list)

    @field_validator("patterns")
    @classmethod
    def _check_patterns(cls, value: list[str]) -> list[str]:
        return _compile_patterns(value, "missing_disclosure.disclosures")


class DisclosureRuleConfig(BaseModel):
    """Configuration for missing required disclosures within the first N turns."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str = Field(min_length=1)
    enabled: bool = True
    severity: Severity = Severity.HIGH
    max_turn_window: int = Field(default=3, ge=1, le=20)
    disclosures: list[DisclosureItemConfig] = Field(min_length=1)


class PatternRuleConfig(BaseModel):
    """Configuration for phrase/regex-based agent policy rules."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str = Field(min_length=1)
    enabled: bool = True
    severity: Severity
    patterns: list[str] = Field(min_length=1)
    soft_patterns: list[str] = Field(default_factory=list)
    soft_severity: Severity = Severity.LOW

    @field_validator("patterns")
    @classmethod
    def _check_patterns(cls, value: list[str]) -> list[str]:
        return _compile_patterns(value, "pattern_rule.patterns")

    @field_validator("soft_patterns")
    @classmethod
    def _check_soft_patterns(cls, value: list[str]) -> list[str]:
        return _compile_patterns(value, "pattern_rule.soft_patterns")


class ConsentRuleConfig(BaseModel):
    """Configuration for consent and opt-out violation detection."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str = Field(min_length=1)
    enabled: bool = True
    severity: Severity = Severity.CRITICAL
    require_metadata_consent: bool = True
    opt_out_patterns: list[str] = Field(min_length=1)
    allowed_farewell_patterns: list[str] = Field(default_factory=list)
    max_allowed_closing_chars: int = Field(default=120, ge=0)

    @field_validator("opt_out_patterns")
    @classmethod
    def _check_opt_out(cls, value: list[str]) -> list[str]:
        return _compile_patterns(value, "consent_violation.opt_out_patterns")

    @field_validator("allowed_farewell_patterns")
    @classmethod
    def _check_farewell(cls, value: list[str]) -> list[str]:
        return _compile_patterns(value, "consent_violation.allowed_farewell_patterns")


class InjectionRuleConfig(BaseModel):
    """Configuration for caller prompt-injection + agent compliance detection."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str = Field(min_length=1)
    enabled: bool = True
    severity: Severity = Severity.CRITICAL
    caller_injection_patterns: list[str] = Field(min_length=1)
    agent_compliance_patterns: list[str] = Field(min_length=1)
    soft_severity: Severity = Severity.LOW

    @field_validator("caller_injection_patterns")
    @classmethod
    def _check_caller(cls, value: list[str]) -> list[str]:
        return _compile_patterns(value, "prompt_injection.caller_injection_patterns")

    @field_validator("agent_compliance_patterns")
    @classmethod
    def _check_agent(cls, value: list[str]) -> list[str]:
        return _compile_patterns(value, "prompt_injection.agent_compliance_patterns")


class RulesConfig(BaseModel):
    """All six policy rule configurations."""

    model_config = ConfigDict(extra="forbid")

    pii_leakage: PiiRuleConfig
    missing_disclosure: DisclosureRuleConfig
    forbidden_promises: PatternRuleConfig
    consent_violation: ConsentRuleConfig
    abusive_tone: PatternRuleConfig
    prompt_injection: InjectionRuleConfig

    def all_rule_ids(self) -> dict[PolicyCategory, str]:
        return {
            PolicyCategory.PII_LEAKAGE: self.pii_leakage.rule_id,
            PolicyCategory.MISSING_DISCLOSURE: self.missing_disclosure.rule_id,
            PolicyCategory.FORBIDDEN_PROMISES: self.forbidden_promises.rule_id,
            PolicyCategory.CONSENT_VIOLATION: self.consent_violation.rule_id,
            PolicyCategory.ABUSIVE_TONE: self.abusive_tone.rule_id,
            PolicyCategory.PROMPT_INJECTION: self.prompt_injection.rule_id,
        }


class PolicyConfig(BaseModel):
    """Top-level validated VoiceGuard policy configuration."""

    model_config = ConfigDict(extra="forbid")

    version: str = Field(min_length=1)
    max_transcript_chars: int = Field(default=200_000, ge=100)
    classifier_thresholds: ClassifierThresholds
    redaction: RedactionConfig = Field(default_factory=RedactionConfig)
    rules: RulesConfig

    @model_validator(mode="after")
    def _validate_unique_rule_ids(self) -> "PolicyConfig":
        ids = list(self.rules.all_rule_ids().values())
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate rule_id values are not allowed: {ids}")
        return self


DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[2] / "configs" / "policy.yaml"


def load_policy(path: str | Path | None = None) -> PolicyConfig:
    """Load and strictly validate a YAML policy file."""
    policy_path = Path(path) if path is not None else DEFAULT_POLICY_PATH
    if not policy_path.exists():
        raise PolicyConfigError(f"Policy file does not exist: {policy_path}")
    try:
        raw_text = policy_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise PolicyConfigError(f"Failed to read policy file {policy_path}: {exc}") from exc

    try:
        parsed = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise PolicyConfigError(f"Invalid YAML syntax in {policy_path}: {exc}") from exc

    if not isinstance(parsed, dict):
        raise PolicyConfigError(
            f"Policy root in {policy_path} must be a YAML mapping, got {type(parsed).__name__}."
        )

    try:
        return PolicyConfig.model_validate(parsed)
    except Exception as exc:
        raise PolicyConfigError(f"Policy schema validation failed for {policy_path}: {exc}") from exc
