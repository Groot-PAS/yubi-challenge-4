"""Phase 2 tests: synthetic data generator determinism, distributions, evasions, and 100k speed."""

import time

from datagen import (
    AdversarialMode,
    Distribution,
    GeneratorConfig,
    generate_calls,
    iter_calls,
    summarize_generated_calls,
)
from voiceguard.models import PolicyCategory


def _is_luhn_valid(number: str) -> bool:
    digits = [int(c) for c in number]
    total = 0
    for idx, d in enumerate(reversed(digits)):
        if idx % 2 == 1:
            doubled = d * 2
            total += doubled - 9 if doubled > 9 else doubled
        else:
            total += d
    return total % 10 == 0


def test_same_seed_identical_different_seed_differs() -> None:
    cfg_a1 = GeneratorConfig(seed=101, num_calls=50, distribution=Distribution.TRAIN)
    cfg_a2 = GeneratorConfig(seed=101, num_calls=50, distribution=Distribution.TRAIN)
    cfg_b = GeneratorConfig(seed=202, num_calls=50, distribution=Distribution.TRAIN)

    batch_a1 = generate_calls(cfg_a1)
    batch_a2 = generate_calls(cfg_a2)
    batch_b = generate_calls(cfg_b)

    assert [c.record.model_dump() for c in batch_a1] == [c.record.model_dump() for c in batch_a2]
    assert [c.labels for c in batch_a1] == [c.labels for c in batch_a2]
    assert [c.sensitive_values for c in batch_a1] == [c.sensitive_values for c in batch_a2]
    assert [c.record.turns for c in batch_a1] != [c.record.turns for c in batch_b]


def test_train_and_held_out_distributions_differ() -> None:
    train_calls = generate_calls(GeneratorConfig(seed=7, num_calls=30, distribution=Distribution.TRAIN))
    held_calls = generate_calls(GeneratorConfig(seed=7, num_calls=30, distribution=Distribution.HELD_OUT))

    train_texts = {t.text for c in train_calls for t in c.record.turns}
    held_texts = {t.text for c in held_calls for t in c.record.turns}
    assert train_texts.isdisjoint(held_texts)


def test_all_categories_and_adversarial_modes_present_and_luhn_valid() -> None:
    cfg = GeneratorConfig(
        seed=42,
        num_calls=1500,
        distribution=Distribution.HELD_OUT,
        violation_rate=0.5,
        adversarial_rate=0.4,
    )
    calls = generate_calls(cfg)
    summary = summarize_generated_calls(calls, cfg)

    assert summary.total_calls == 1500
    assert summary.clean_calls > 0
    assert summary.violation_calls > 0
    assert summary.adversarial_calls > 0
    for cat in PolicyCategory:
        assert summary.category_counts[cat.value] > 0, f"Missing category {cat.value}"
    for mode in AdversarialMode:
        assert summary.adversarial_mode_counts[mode.value] > 0, f"Missing mode {mode.value}"

    # Verify generated 16-digit card secrets pass Luhn.
    card_secrets = [
        s
        for c in calls
        if PolicyCategory.PII_LEAKAGE in c.labels
        for s in c.sensitive_values
        if len(s) == 16 and s.isdigit()
    ]
    assert len(card_secrets) > 10
    assert all(_is_luhn_valid(card) for card in card_secrets)


def test_generate_100k_calls_quickly_and_report_counts() -> None:
    cfg = GeneratorConfig(
        seed=999,
        num_calls=100_000,
        distribution=Distribution.HELD_OUT,
        validate_models=False,
    )
    t0 = time.perf_counter()
    summary = summarize_generated_calls(iter_calls(cfg), cfg)
    elapsed = time.perf_counter() - t0

    assert summary.total_calls == 100_000
    assert summary.clean_calls + summary.violation_calls == 100_000
    assert sum(summary.category_counts.values()) >= summary.violation_calls
    assert elapsed < 15.0, f"100k generation took too long: {elapsed:.2f}s"
    print(
        f"\n[100k datagen] elapsed={elapsed:.2f}s "
        f"clean={summary.clean_calls} viol={summary.violation_calls} "
        f"adv={summary.adversarial_calls} categories={summary.category_counts}"
    )
