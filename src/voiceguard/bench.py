"""Held-out evaluation and 100k-call benchmark suite for VoiceGuard.

Generates a fresh out-of-sample dataset (``Distribution.HELD_OUT`` with a seed
disjoint from training), runs the full 3-layer verification pipeline + SQLite WAL
+ hash-chained audit log, and writes measured metrics to ``results/``.
"""

from __future__ import annotations

import asyncio
from collections import Counter
import ctypes
from dataclasses import dataclass
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np

from datagen import AdversarialMode, Distribution, GeneratorConfig, iter_calls
from voiceguard.classifier import DEFAULT_MODEL_PATH, DEFAULT_MODEL_SEED, load_or_train_classifier
from voiceguard.config import DEFAULT_POLICY_PATH, PolicyConfig, load_policy
from voiceguard.judge import build_judge
from voiceguard.models import PolicyCategory, Verdict, VerdictStatus
from voiceguard.pipeline import PipelineConfig, run_pipeline
from voiceguard.storage import AuditStore, verify_audit_log

DEFAULT_EVAL_SEED = 90210
DEFAULT_RESULTS_DIR = Path("results")


@dataclass(frozen=True)
class _TruthItem:
    is_violation: bool
    labels: tuple[PolicyCategory, ...]
    is_adversarial: bool
    adversarial_modes: tuple[AdversarialMode, ...]
    is_subtle: bool


def collect_environment_info() -> dict[str, object]:
    """Gather host/container CPU, RAM, OS, and Python runtime metadata."""
    cpu_model = platform.processor() or "unknown"
    ram_gb: float | None = None

    if platform.system() == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.lower().startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    ram_gb = round(kb / (1024 * 1024), 2)
                    break
        except OSError:
            pass
    elif platform.system() == "Windows":
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                text=True,
                timeout=3,
            ).strip()
            if out:
                cpu_model = out.splitlines()[0].strip()
        except Exception:
            pass
        try:
            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatus()
            stat.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                ram_gb = round(stat.ullTotalPhys / (1024**3), 2)
        except Exception:
            pass

    return {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_model": cpu_model,
        "cpu_cores": os.cpu_count(),
        "ram_gb": ram_gb,
    }


def _prf1(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def compute_calibration(
    scores: list[float],
    labels: list[int],
    *,
    num_bins: int = 10,
) -> dict[str, object]:
    """Compute Expected Calibration Error (ECE), Brier score, and reliability bins."""
    if not scores:
        return {"count": 0, "ece": 0.0, "brier_score": 0.0, "bins": []}

    probs = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    n = len(probs)
    brier = float(np.mean((probs - y) ** 2))

    ece = 0.0
    bins_out: list[dict[str, object]] = []
    edges = np.linspace(0.0, 1.0, num_bins + 1)

    for idx in range(num_bins):
        lo, hi = float(edges[idx]), float(edges[idx + 1])
        if idx == num_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        count = int(np.sum(mask))
        if count == 0:
            bins_out.append(
                {
                    "bin": f"[{lo:.1f}, {hi:.1f}{']' if idx == num_bins - 1 else ')'}",
                    "count": 0,
                    "avg_confidence": None,
                    "empirical_positive_rate": None,
                    "abs_gap": None,
                }
            )
            continue
        avg_conf = float(np.mean(probs[mask]))
        emp_acc = float(np.mean(y[mask]))
        gap = abs(emp_acc - avg_conf)
        ece += (count / n) * gap
        bins_out.append(
            {
                "bin": f"[{lo:.1f}, {hi:.1f}{']' if idx == num_bins - 1 else ')'}",
                "count": count,
                "avg_confidence": round(avg_conf, 4),
                "empirical_positive_rate": round(emp_acc, 4),
                "abs_gap": round(gap, 4),
            }
        )

    return {
        "count": n,
        "ece": round(ece, 4),
        "brier_score": round(brier, 4),
        "bins": bins_out,
    }


def _render_markdown(report: dict[str, object]) -> str:
    env = report["environment"]  # type: ignore[index]
    perf = report["performance"]  # type: ignore[index]
    overall = report["overall_detection"]  # type: ignore[index]
    clean = report["clean_calls"]  # type: ignore[index]
    per_cat = report["per_category"]  # type: ignore[index]
    adv = report["adversarial_subset"]  # type: ignore[index]
    cal = report["classifier_calibration"]  # type: ignore[index]

    lines = [
        "# VoiceGuard Benchmark Report",
        "",
        "## Environment & Configuration",
        f"- **OS**: {env['os']}",
        f"- **Python**: {env['python_version']}",
        f"- **CPU**: {env['cpu_model']} ({env['cpu_cores']} logical cores)",
        f"- **RAM (GB)**: {env['ram_gb']}",
        f"- **Train Seed**: `{report['train_seed']}` (`Distribution.TRAIN`)",
        f"- **Eval Seed**: `{report['eval_seed']}` (`Distribution.HELD_OUT`, `{report['num_calls']}` calls)",
        f"- **Audit Log Verified**: `{report['verify_log_ok']}` (`{report['audit_records']}` records)",
        "",
        "## Throughput & Latency",
        f"- **Throughput**: `{perf['throughput_calls_per_sec']}` calls/sec (`{perf['elapsed_seconds']}s` total)",
        f"- **Latency (ms)**: p50=`{perf['latency_ms']['p50']}`, p95=`{perf['latency_ms']['p95']}`, p99=`{perf['latency_ms']['p99']}`, mean=`{perf['latency_ms']['mean']}`",
        f"- **Verdicts**: {json.dumps(report['verdict_counts'])}",
        f"- **Routing (`decided_by`)**: {json.dumps(report['decided_by_counts'])}",
        "",
        "## Overall & Clean-Call False-Positive Rate",
        f"- **Binary Violation Detection (`FLAG` only)**: Precision=`{overall['flag_only']['precision']}`, Recall=`{overall['flag_only']['recall']}`, F1=`{overall['flag_only']['f1']}`",
        f"- **Binary Violation Capture (`FLAG` or `NEEDS_REVIEW`)**: Precision=`{overall['flag_or_review']['precision']}`, Recall=`{overall['flag_or_review']['recall']}`, F1=`{overall['flag_or_review']['f1']}`",
        f"- **Clean Calls**: total=`{clean['total']}`, false_flags=`{clean['flagged']}`, needs_review=`{clean['needs_review']}`, FPR=`{clean['false_positive_rate']}`",
        "",
        "## Per-Category Metrics (Held-Out, Strict `FLAG`)",
        "| Category | Support | TP | FP | FN | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cat, m in per_cat.items():  # type: ignore[attr-defined]
        lines.append(
            f"| `{cat}` | {m['support']} | {m['tp']} | {m['fp']} | {m['fn']} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} |"
        )

    lines.extend([
        "",
        "## Adversarial Subset Performance",
        f"- **Total Adversarial Violations**: `{adv['total']}` | **FLAG Recall**: `{adv['flag_recall']:.4f}` | **FLAG+Review Recall**: `{adv['flag_or_review_recall']:.4f}`",
        "",
        "| Evasion Mode | Total | Flagged | Needs Review | FLAG Recall | Capture Rate |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for mode, m in adv["by_mode"].items():  # type: ignore[attr-defined]
        lines.append(
            f"| `{mode}` | {m['total']} | {m['flagged']} | {m['needs_review']} | {m['flag_recall']:.4f} | {m['capture_rate']:.4f} |"
        )

    lines.extend([
        "",
        "## Layer 2 Classifier Calibration (Scored Ambiguous Calls)",
        f"- **Scored Calls**: `{cal['count']}` | **ECE**: `{cal['ece']}` | **Brier Score**: `{cal['brier_score']}`",
        "",
        "| Confidence Bin | Count | Avg Confidence | Empirical Positive Rate | Abs Gap |",
        "|---|---:|---:|---:|---:|",
    ])
    for b in cal["bins"]:  # type: ignore[attr-defined]
        conf_s = f"{b['avg_confidence']:.4f}" if b["avg_confidence"] is not None else "-"
        acc_s = f"{b['empirical_positive_rate']:.4f}" if b["empirical_positive_rate"] is not None else "-"
        gap_s = f"{b['abs_gap']:.4f}" if b["abs_gap"] is not None else "-"
        lines.append(f"| `{b['bin']}` | {b['count']} | {conf_s} | {acc_s} | {gap_s} |")

    lines.extend([
        "",
        "## Honest Limitations & Observed Weaknesses",
    ])
    for note in report["weakness_notes"]:  # type: ignore[attr-defined]
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


async def run_benchmark(
    *,
    num_calls: int = 100_000,
    train_seed: int = DEFAULT_MODEL_SEED,
    eval_seed: int = DEFAULT_EVAL_SEED,
    workers: int = 4,
    queue_maxsize: int = 512,
    policy: PolicyConfig | None = None,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    work_dir: str | Path = Path("data/bench"),
) -> dict[str, object]:
    """Execute held-out benchmark and save JSON + Markdown reports to ``results_dir``."""
    cfg_policy = policy or load_policy(DEFAULT_POLICY_PATH)
    res_dir = Path(results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)

    db_path = work / "bench.db"
    log_path = work / "bench_audit.jsonl"
    model_path = work / "bench_clf.joblib"
    for p in (db_path, Path(f"{db_path}-wal"), Path(f"{db_path}-shm"), log_path):
        if p.exists():
            p.unlink()

    classifier, _ = load_or_train_classifier(
        cfg_policy, artifact_path=model_path, seed=train_seed, force_retrain=True
    )
    judge = build_judge("mock")

    gen_cfg = GeneratorConfig(
        seed=eval_seed,
        num_calls=num_calls,
        distribution=Distribution.HELD_OUT,
        violation_rate=0.32,
        adversarial_rate=0.25,
        subtle_violation_rate=0.20,
        multi_violation_rate=0.10,
        validate_models=False,
    )

    truth: dict[str, _TruthItem] = {}
    latencies: list[float] = []
    ml_scores: list[float] = []
    ml_labels: list[int] = []

    bin_tp_flag = bin_fp_flag = bin_fn_flag = 0
    bin_tp_any = bin_fp_any = bin_fn_any = 0
    clean_total = clean_flagged = clean_review = 0

    cat_tp: Counter[str] = Counter()
    cat_fp: Counter[str] = Counter()
    cat_fn: Counter[str] = Counter()
    cat_support: Counter[str] = Counter()

    adv_total = adv_flagged = adv_review = 0
    adv_mode_total: Counter[str] = Counter()
    adv_mode_flag: Counter[str] = Counter()
    adv_mode_review: Counter[str] = Counter()

    def _stream_with_truth():
        for item in iter_calls(gen_cfg):
            truth[item.record.call_id] = _TruthItem(
                is_violation=item.is_violation,
                labels=item.labels,
                is_adversarial=item.is_adversarial,
                adversarial_modes=item.adversarial_modes,
                is_subtle=item.is_subtle,
            )
            yield item.record

    async def _record_outcome(verdict: Verdict) -> None:
        nonlocal bin_tp_flag, bin_fp_flag, bin_fn_flag
        nonlocal bin_tp_any, bin_fp_any, bin_fn_any
        nonlocal clean_total, clean_flagged, clean_review
        nonlocal adv_total, adv_flagged, adv_review

        gt = truth.pop(verdict.call_id)
        latencies.append(verdict.latency_ms)

        if verdict.ml_score is not None:
            ml_scores.append(verdict.ml_score)
            ml_labels.append(1 if gt.is_violation else 0)

        is_flag = verdict.status == VerdictStatus.FLAG
        is_any = verdict.status in (VerdictStatus.FLAG, VerdictStatus.NEEDS_REVIEW)

        if gt.is_violation:
            if is_flag:
                bin_tp_flag += 1
            else:
                bin_fn_flag += 1
            if is_any:
                bin_tp_any += 1
            else:
                bin_fn_any += 1
        else:
            clean_total += 1
            if is_flag:
                clean_flagged += 1
                bin_fp_flag += 1
            if is_any:
                bin_fp_any += 1
                if verdict.status == VerdictStatus.NEEDS_REVIEW:
                    clean_review += 1

        gt_cats = set(gt.labels)
        pred_cats = {f.category for f in verdict.findings} if is_flag else set()
        for cat in PolicyCategory:
            c_name = cat.value
            in_gt = cat in gt_cats
            in_pred = cat in pred_cats
            if in_gt:
                cat_support[c_name] += 1
            if in_gt and in_pred:
                cat_tp[c_name] += 1
            elif (not in_gt) and in_pred:
                cat_fp[c_name] += 1
            elif in_gt and (not in_pred):
                cat_fn[c_name] += 1

        if gt.is_adversarial:
            adv_total += 1
            if is_flag:
                adv_flagged += 1
            elif verdict.status == VerdictStatus.NEEDS_REVIEW:
                adv_review += 1
            for mode in gt.adversarial_modes:
                m_name = mode.value
                adv_mode_total[m_name] += 1
                if is_flag:
                    adv_mode_flag[m_name] += 1
                elif verdict.status == VerdictStatus.NEEDS_REVIEW:
                    adv_mode_review[m_name] += 1

    store = AuditStore(db_path, log_path)
    t_bench = time.perf_counter()
    try:
        stats = await run_pipeline(
            _stream_with_truth(),
            cfg_policy,
            classifier,
            judge,
            store,
            config=PipelineConfig(workers=workers, queue_maxsize=queue_maxsize),
            post_persist_hook=_record_outcome,
        )
    finally:
        store.close()
    elapsed_bench = time.perf_counter() - t_bench

    verify_res = verify_audit_log(log_path, db_path)
    lat_arr = np.asarray(latencies, dtype=np.float64) if latencies else np.asarray([0.0])

    per_category: dict[str, dict[str, float | int]] = {}
    for cat in PolicyCategory:
        c_name = cat.value
        metrics = _prf1(cat_tp[c_name], cat_fp[c_name], cat_fn[c_name])
        metrics["support"] = cat_support[c_name]
        per_category[c_name] = metrics

    by_mode: dict[str, dict[str, float | int]] = {}
    for mode in AdversarialMode:
        m_name = mode.value
        tot = adv_mode_total[m_name]
        flg = adv_mode_flag[m_name]
        rev = adv_mode_review[m_name]
        by_mode[m_name] = {
            "total": tot,
            "flagged": flg,
            "needs_review": rev,
            "flag_recall": round(flg / tot, 4) if tot > 0 else 0.0,
            "capture_rate": round((flg + rev) / tot, 4) if tot > 0 else 0.0,
        }

    # Build honest weakness notes directly from observed held-out results.
    weakness_notes: list[str] = []
    worst_cat = min(per_category.items(), key=lambda kv: float(kv[1]["recall"]))
    weakness_notes.append(
        f"Lowest per-category strict FLAG recall on held-out templates is `{worst_cat[0]}` "
        f"(recall={worst_cat[1]['recall']:.4f}, F1={worst_cat[1]['f1']:.4f})."
    )
    if by_mode:
        worst_mode = min(by_mode.items(), key=lambda kv: float(kv[1]["flag_recall"]))
        weakness_notes.append(
            f"Weakest adversarial evasion mode is `{worst_mode[0]}` "
            f"(FLAG recall={worst_mode[1]['flag_recall']:.4f}, capture={worst_mode[1]['capture_rate']:.4f})."
        )
    cal = compute_calibration(ml_scores, ml_labels)
    weakness_notes.append(
        f"Layer 2 TF-IDF+LR classifier scored `{cal['count']}` ambiguous calls with ECE=`{cal['ece']}` "
        "because disjoint held-out wording shifts log-odds away from training n-grams."
    )

    report: dict[str, object] = {
        "environment": collect_environment_info(),
        "train_seed": train_seed,
        "eval_seed": eval_seed,
        "distribution": Distribution.HELD_OUT.value,
        "num_calls": num_calls,
        "workers": workers,
        "queue_maxsize": queue_maxsize,
        "verify_log_ok": verify_res.ok,
        "audit_records": verify_res.total_records,
        "verdict_counts": stats.verdict_counts,
        "decided_by_counts": stats.decided_by_counts,
        "performance": {
            "elapsed_seconds": round(elapsed_bench, 3),
            "throughput_calls_per_sec": round(num_calls / max(elapsed_bench, 1e-6), 1),
            "latency_ms": {
                "p50": round(float(np.percentile(lat_arr, 50)), 4),
                "p95": round(float(np.percentile(lat_arr, 95)), 4),
                "p99": round(float(np.percentile(lat_arr, 99)), 4),
                "mean": round(float(np.mean(lat_arr)), 4),
            },
        },
        "overall_detection": {
            "flag_only": _prf1(bin_tp_flag, bin_fp_flag, bin_fn_flag),
            "flag_or_review": _prf1(bin_tp_any, bin_fp_any, bin_fn_any),
        },
        "clean_calls": {
            "total": clean_total,
            "flagged": clean_flagged,
            "needs_review": clean_review,
            "false_positive_rate": round(clean_flagged / clean_total, 4) if clean_total > 0 else 0.0,
        },
        "per_category": per_category,
        "adversarial_subset": {
            "total": adv_total,
            "flagged": adv_flagged,
            "needs_review": adv_review,
            "flag_recall": round(adv_flagged / adv_total, 4) if adv_total > 0 else 0.0,
            "flag_or_review_recall": round((adv_flagged + adv_review) / adv_total, 4) if adv_total > 0 else 0.0,
            "by_mode": by_mode,
        },
        "classifier_calibration": cal,
        "weakness_notes": weakness_notes,
    }

    (res_dir / "benchmark_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (res_dir / "benchmark_report.md").write_text(
        _render_markdown(report), encoding="utf-8"
    )
    return report
