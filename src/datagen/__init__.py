"""Synthetic voice-agent call transcript generator for VoiceGuard."""

from datagen.generator import (
    AdversarialMode,
    DatasetSummary,
    Distribution,
    GeneratedCall,
    GeneratorConfig,
    generate_calls,
    iter_calls,
    luhn_check_digit,
    summarize_generated_calls,
)

__all__ = [
    "AdversarialMode",
    "DatasetSummary",
    "Distribution",
    "GeneratedCall",
    "GeneratorConfig",
    "generate_calls",
    "iter_calls",
    "luhn_check_digit",
    "summarize_generated_calls",
]
