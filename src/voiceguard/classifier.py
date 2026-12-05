"""Layer 2 calibrated TF-IDF + LogisticRegression classifier for VoiceGuard.

Layer 2 is invoked ONLY on calls that Layer 1 marks ambiguous (soft/borderline
findings). It trains deterministically offline on synthetic TRAIN-distribution
calls with a fixed seed and uses Platt scaling (CalibratedClassifierCV) so its
probability outputs remain well calibrated against config-driven thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from datagen import Distribution, GeneratorConfig, iter_calls
from voiceguard.config import PolicyConfig
from voiceguard.models import CallRecord, Speaker
from voiceguard.normalize import normalize_with_map
from voiceguard.redaction import redact_call_record
from voiceguard.rules import evaluate_rules

DEFAULT_MODEL_SEED = 202601
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "data" / "layer2_classifier.joblib"


def featurize_call(call: CallRecord) -> str:
    """Convert agent utterances into normalized text for TF-IDF scoring.

    Using agent turns prevents adversarial caller prompts (such as refused
    prompt injections or caller frustration) from inflating agent risk scores.
    """
    parts: list[str] = [f"calltype_{call.metadata.call_type.lower()}"]
    for turn in call.turns:
        if turn.speaker != Speaker.AGENT:
            continue
        norm, _ = normalize_with_map(turn.text, decode_leet=True)
        if norm:
            parts.append(norm)
    return " | ".join(parts)


@dataclass
class TrainingSummary:
    """Metadata describing a trained Layer 2 classifier artifact."""

    seed: int
    total_generated: int
    ambiguous_samples: int
    positive_samples: int
    negative_samples: int
    train_seconds: float
    artifact_path: str | None = None


class RiskClassifier:
    """Probability-calibrated text classifier scoring ambiguous calls."""

    def __init__(self, pipeline: Pipeline | CalibratedClassifierCV, seed: int) -> None:
        self.pipeline = pipeline
        self.seed = seed

    def score_call(self, call: CallRecord) -> float:
        """Return calibrated probability in [0.0, 1.0] that ``call`` is a violation."""
        text = featurize_call(call)
        proba = float(self.pipeline.predict_proba([text])[0][1])
        return min(1.0, max(0.0, proba))

    def score_calls(self, calls: list[CallRecord]) -> list[float]:
        """Batch-score multiple ambiguous calls."""
        if not calls:
            return []
        texts = [featurize_call(c) for c in calls]
        probs = self.pipeline.predict_proba(texts)[:, 1]
        return [min(1.0, max(0.0, float(p))) for p in probs]

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": self.pipeline, "seed": self.seed}, target)
        return target

    @classmethod
    def load(cls, path: str | Path) -> "RiskClassifier":
        payload = joblib.load(Path(path))
        return cls(pipeline=payload["pipeline"], seed=int(payload["seed"]))


def train_classifier(
    policy: PolicyConfig,
    *,
    seed: int = DEFAULT_MODEL_SEED,
    num_train_calls: int = 8_000,
    artifact_path: str | Path | None = None,
) -> tuple[RiskClassifier, TrainingSummary]:
    """Train a calibrated word+char TF-IDF LogisticRegression model on synthetic TRAIN calls."""
    t0 = time.perf_counter()
    cfg = GeneratorConfig(
        seed=seed,
        num_calls=num_train_calls,
        distribution=Distribution.TRAIN,
        violation_rate=0.45,
        adversarial_rate=0.15,
        subtle_violation_rate=0.70,
        multi_violation_rate=0.05,
        validate_models=False,
    )

    texts: list[str] = []
    labels: list[int] = []

    # Train on the ambiguous/subtle band where Layer 1 delegates to Layer 2,
    # redacting PII first so tokens match runtime inference.
    for item in iter_calls(cfg):
        rule_res = evaluate_rules(item.record, policy)
        if rule_res.decided_flag:
            continue
        if rule_res.is_ambiguous or item.is_subtle:
            redacted = redact_call_record(item.record, policy)
            texts.append(featurize_call(redacted))
            labels.append(1 if item.is_violation else 0)

    y = np.array(labels, dtype=np.int64)
    if len(texts) < 20 or len(np.unique(y)) < 2:
        raise RuntimeError(
            f"Insufficient training diversity (samples={len(texts)}, classes={np.unique(y)})."
        )

    features = FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=2,
                max_features=8000,
                sublinear_tf=True,
            ),
        ),
        (
            "char",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=3,
                max_features=12000,
                sublinear_tf=True,
            ),
        ),
    ])

    base = Pipeline([
        ("features", features),
        (
            "lr",
            LogisticRegression(
                C=1.5,
                max_iter=500,
                random_state=seed,
            ),
        ),
    ])

    calibrated = CalibratedClassifierCV(estimator=base, method="sigmoid", cv=5)
    calibrated.fit(texts, y)

    classifier = RiskClassifier(pipeline=calibrated, seed=seed)
    saved_str: str | None = None
    if artifact_path is not None:
        saved = classifier.save(artifact_path)
        saved_str = str(saved)

    summary = TrainingSummary(
        seed=seed,
        total_generated=num_train_calls,
        ambiguous_samples=len(texts),
        positive_samples=int(np.sum(y == 1)),
        negative_samples=int(np.sum(y == 0)),
        train_seconds=round(time.perf_counter() - t0, 3),
        artifact_path=saved_str,
    )
    return classifier, summary


def load_or_train_classifier(
    policy: PolicyConfig,
    *,
    artifact_path: str | Path = DEFAULT_MODEL_PATH,
    seed: int = DEFAULT_MODEL_SEED,
    force_retrain: bool = False,
) -> tuple[RiskClassifier, TrainingSummary | None]:
    """Load existing classifier artifact or deterministically train a fresh one."""
    target = Path(artifact_path)
    if target.exists() and not force_retrain:
        clf = RiskClassifier.load(target)
        if clf.seed == seed:
            return clf, None
    clf, summary = train_classifier(policy, seed=seed, artifact_path=target)
    return clf, summary
