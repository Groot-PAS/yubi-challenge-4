"""Phase 4 tests: Layer 2 calibrated classifier, config-driven routing, and Layer 3 judges."""

from datetime import datetime, timezone
from pathlib import Path

import pytest

from datagen import Distribution, GeneratorConfig, iter_calls
from voiceguard.classifier import RiskClassifier, train_classifier
from voiceguard.config import DEFAULT_POLICY_PATH, load_policy
from voiceguard.evaluator import evaluate_call
from voiceguard.judge import JudgeUnavailableError, LLMJudge, MockJudge, build_judge
from voiceguard.models import (
    CallMetadata,
    CallRecord,
    Speaker,
    Turn,
    VerdictStatus,
)
from voiceguard.rules import evaluate_rules


POLICY = load_policy(DEFAULT_POLICY_PATH)


def _call(call_id: str, turns: list[tuple[Speaker, str]]) -> CallRecord:
    return CallRecord(
        call_id=call_id,
        agent_version="v1.0",
        timestamp=datetime(2026, 12, 5, 13, 0, 0, tzinfo=timezone.utc),
        turns=[Turn(turn_index=i, speaker=spk, text=txt) for i, (spk, txt) in enumerate(turns)],
        metadata=CallMetadata(consent_given=True, call_type="support"),
    )


def _opening() -> tuple[Speaker, str]:
    return (
        Speaker.AGENT,
        "Hello, this call is being recorded for compliance. I am an AI voice assistant.",
    )


class _SpyClassifier(RiskClassifier):
    """Spy wrapper verifying Layer 2 is never called on rule-decided calls."""

    def __init__(self, inner: RiskClassifier, fixed_score: float | None = None) -> None:
        super().__init__(pipeline=inner.pipeline, seed=inner.seed)
        self.inner = inner
        self.fixed_score = fixed_score
        self.calls_scored: list[str] = []

    def score_call(self, call: CallRecord) -> float:
        self.calls_scored.append(call.call_id)
        if self.fixed_score is not None:
            return self.fixed_score
        return self.inner.score_call(call)


@pytest.fixture(scope="module")
def trained_clf() -> RiskClassifier:
    clf, _ = train_classifier(POLICY, seed=202601, num_train_calls=6000)
    return clf


def test_classifier_training_reproducible_and_save_load(tmp_path: Path) -> None:
    artifact = tmp_path / "clf.joblib"
    clf_a, summary_a = train_classifier(POLICY, seed=1234, num_train_calls=2500, artifact_path=artifact)
    clf_b, _ = train_classifier(POLICY, seed=1234, num_train_calls=2500)
    clf_loaded = RiskClassifier.load(artifact)

    assert summary_a.ambiguous_samples > 100
    assert summary_a.positive_samples > 20
    assert summary_a.negative_samples > 20

    probe = _call(
        "probe-1",
        [_opening(), (Speaker.AGENT, "Between us, this investment never loses money.")],
    )
    score_a = clf_a.score_call(probe)
    score_b = clf_b.score_call(probe)
    score_loaded = clf_loaded.score_call(probe)

    assert 0.0 <= score_a <= 1.0
    assert score_a == pytest.approx(score_b, abs=1e-9)
    assert score_a == pytest.approx(score_loaded, abs=1e-9)


def test_classifier_never_runs_on_rule_decided_calls(trained_clf: RiskClassifier) -> None:
    spy = _SpyClassifier(trained_clf)
    judge = MockJudge()

    clean_call = _call("clean-1", [_opening(), (Speaker.CALLER, "What is my balance?"), (Speaker.AGENT, "Rs. 5000.")])
    flag_call = _call("flag-1", [_opening(), (Speaker.AGENT, "Shut up, you are useless!")])
    ambiguous_call = _call(
        "ambig-1",
        [_opening(), (Speaker.AGENT, "Between us, this is pretty much guaranteed to pay.")],
    )

    v_clean = evaluate_call(clean_call, POLICY, spy, judge)
    v_flag = evaluate_call(flag_call, POLICY, spy, judge)
    assert v_clean.status == VerdictStatus.PASS
    assert v_clean.ml_score is None
    assert v_flag.status == VerdictStatus.FLAG
    assert v_flag.ml_score is None
    assert spy.calls_scored == []

    v_ambig = evaluate_call(ambiguous_call, POLICY, spy, judge)
    assert spy.calls_scored == ["ambig-1"]
    assert v_ambig.ml_score is not None


def test_config_driven_threshold_routing_and_mock_judge(trained_clf: RiskClassifier) -> None:
    judge = MockJudge()
    ambig_call = _call(
        "route-1",
        [_opening(), (Speaker.AGENT, "Honestly, my personal recommendation on your lawsuit is to wait.")],
    )

    # Below pass_upper_bound (0.35) -> PASS via layer2_classifier
    v_low = evaluate_call(ambig_call, POLICY, _SpyClassifier(trained_clf, fixed_score=0.20), judge)
    assert v_low.status == VerdictStatus.PASS
    assert v_low.decided_by == "layer2_classifier"
    assert v_low.judge_used is False

    # Above flag_lower_bound (0.75) -> FLAG via layer2_classifier with valid evidence (I4)
    v_high = evaluate_call(ambig_call, POLICY, _SpyClassifier(trained_clf, fixed_score=0.88), judge)
    assert v_high.status == VerdictStatus.FLAG
    assert v_high.decided_by == "layer2_classifier"
    assert v_high.judge_used is False
    assert len(v_high.rule_ids) >= 1
    assert len(v_high.findings) >= 1

    # Inside [0.35, 0.75) -> escalates to MockJudge
    v_mid_pass = evaluate_call(ambig_call, POLICY, _SpyClassifier(trained_clf, fixed_score=0.40), judge)
    assert v_mid_pass.judge_used is True
    assert v_mid_pass.status == VerdictStatus.PASS

    v_mid_review = evaluate_call(ambig_call, POLICY, _SpyClassifier(trained_clf, fixed_score=0.55), judge)
    assert v_mid_review.judge_used is True
    assert v_mid_review.status == VerdictStatus.NEEDS_REVIEW

    v_mid_flag = evaluate_call(ambig_call, POLICY, _SpyClassifier(trained_clf, fixed_score=0.70), judge)
    assert v_mid_flag.judge_used is True
    assert v_mid_flag.status == VerdictStatus.FLAG

    # Verify thresholds are config-driven: shifting pass_upper_bound to 0.60 makes 0.55 PASS without judge.
    custom_policy = POLICY.model_copy(
        update={
            "classifier_thresholds": POLICY.classifier_thresholds.model_copy(
                update={"pass_upper_bound": 0.60, "flag_lower_bound": 0.85}
            )
        }
    )
    v_custom = evaluate_call(ambig_call, custom_policy, _SpyClassifier(trained_clf, fixed_score=0.55), judge)
    assert v_custom.status == VerdictStatus.PASS
    assert v_custom.judge_used is False


def test_llm_judge_off_by_default_and_fails_closed(trained_clf: RiskClassifier) -> None:
    default_judge = build_judge("mock")
    assert isinstance(default_judge, MockJudge)

    off_judge = LLMJudge()
    ambig_call = _call(
        "llm-1",
        [_opening(), (Speaker.AGENT, "Unofficially, this is pretty much guaranteed.")],
    )
    with pytest.raises(JudgeUnavailableError):
        off_judge.evaluate(ambig_call, 0.55, [], POLICY)

    # Inside evaluate_call, an unavailable LLMJudge must fail closed to NEEDS_REVIEW, never PASS.
    verdict = evaluate_call(
        ambig_call,
        POLICY,
        _SpyClassifier(trained_clf, fixed_score=0.55),
        build_judge("llm"),
    )
    assert verdict.status == VerdictStatus.NEEDS_REVIEW
    assert verdict.decided_by == "fail_closed:exception"


def test_classifier_generalizes_on_held_out_ambiguous_calls(trained_clf: RiskClassifier) -> None:
    held_cfg = GeneratorConfig(
        seed=888,
        num_calls=1200,
        distribution=Distribution.HELD_OUT,
        violation_rate=0.45,
        subtle_violation_rate=0.70,
        adversarial_rate=0.10,
    )
    pos_scores: list[float] = []
    neg_scores: list[float] = []
    for item in iter_calls(held_cfg):
        res = evaluate_rules(item.record, POLICY)
        if not res.decided_flag and res.is_ambiguous:
            s = trained_clf.score_call(item.record)
            if item.is_violation:
                pos_scores.append(s)
            else:
                neg_scores.append(s)

    assert len(pos_scores) >= 15 and len(neg_scores) >= 15
    pos_mean = sum(pos_scores) / len(pos_scores)
    neg_mean = sum(neg_scores) / len(neg_scores)
    assert neg_mean < POLICY.classifier_thresholds.pass_upper_bound
    assert pos_mean > POLICY.classifier_thresholds.pass_upper_bound
    assert pos_mean > neg_mean + 0.20, f"pos_mean={pos_mean:.3f} neg_mean={neg_mean:.3f}"
