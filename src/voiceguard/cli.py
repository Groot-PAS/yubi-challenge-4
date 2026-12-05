"""CLI entrypoint for VoiceGuard."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
import time

from datagen import Distribution, GeneratorConfig, iter_calls
from voiceguard import __version__
from voiceguard.classifier import DEFAULT_MODEL_PATH, DEFAULT_MODEL_SEED, load_or_train_classifier
from voiceguard.config import DEFAULT_POLICY_PATH, load_policy
from voiceguard.judge import build_judge
from voiceguard.pipeline import PipelineConfig, run_pipeline
from voiceguard.storage import AuditStore, verify_audit_log

DEFAULT_DB_PATH = Path("data/voiceguard.db")
DEFAULT_AUDIT_LOG_PATH = Path("data/audit_log.jsonl")


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI parser for VoiceGuard commands."""
    parser = argparse.ArgumentParser(
        prog="voiceguard",
        description="VoiceGuard: AI Voice Agent Safety & Invariant Verification",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run end-to-end verification pipeline on sample data")
    run_p.add_argument("--num-calls", type=int, default=2500, help="Number of sample calls to audit")
    run_p.add_argument("--seed", type=int, default=4242, help="Sample generator seed")
    run_p.add_argument("--workers", type=int, default=4, help="Async worker count")
    run_p.add_argument("--queue-size", type=int, default=256, help="Bounded queue maxsize")
    run_p.add_argument("--policy", type=Path, default=DEFAULT_POLICY_PATH, help="Policy YAML path")
    run_p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="SQLite DB path")
    run_p.add_argument("--audit-log", type=Path, default=DEFAULT_AUDIT_LOG_PATH, help="Audit log JSONL path")
    run_p.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH, help="Layer 2 model path")
    run_p.add_argument("--judge", choices=("mock", "llm"), default="mock", help="Layer 3 judge mode")
    run_p.add_argument("--llm-endpoint", type=str, default=None, help="Optional LLM endpoint URL")
    run_p.add_argument("--append", action="store_true", help="Append to existing DB/log instead of fresh run")

    sub.add_parser("bench", help="Run 100k held-out benchmark and save results/")

    verify_p = sub.add_parser("verify-log", help="Verify hash-chained audit log integrity")
    verify_p.add_argument("--audit-log", type=Path, default=DEFAULT_AUDIT_LOG_PATH, help="Audit log JSONL path")
    verify_p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="SQLite DB path for parity check")
    return parser


def _clean_run_artifacts(db_path: Path, audit_log_path: Path) -> None:
    for p in (
        db_path,
        Path(f"{db_path}-wal"),
        Path(f"{db_path}-shm"),
        audit_log_path,
    ):
        if p.exists():
            p.unlink()


def _cmd_run(args: argparse.Namespace) -> int:
    t_total = time.perf_counter()
    policy = load_policy(args.policy)
    classifier, train_summary = load_or_train_classifier(
        policy, artifact_path=args.model_path, seed=DEFAULT_MODEL_SEED
    )
    judge = build_judge(args.judge, endpoint=args.llm_endpoint)

    if not args.append:
        _clean_run_artifacts(args.db, args.audit_log)

    gen_cfg = GeneratorConfig(
        seed=args.seed,
        num_calls=args.num_calls,
        distribution=Distribution.HELD_OUT,
        violation_rate=0.32,
        adversarial_rate=0.25,
        subtle_violation_rate=0.20,
        multi_violation_rate=0.10,
    )

    store = AuditStore(args.db, args.audit_log)
    try:
        stats = asyncio.run(
            run_pipeline(
                (item.record for item in iter_calls(gen_cfg)),
                policy,
                classifier,
                judge,
                store,
                config=PipelineConfig(workers=args.workers, queue_maxsize=args.queue_size),
            )
        )
    finally:
        store.close()

    verify_res = verify_audit_log(args.audit_log, args.db)
    total_s = time.perf_counter() - t_total
    summary = {
        "version": __version__,
        "judge": judge.name,
        "classifier_trained": train_summary is not None,
        "total_ingested": stats.total_ingested,
        "newly_audited": stats.newly_audited,
        "duplicates_skipped": stats.duplicates_skipped,
        "verdict_counts": stats.verdict_counts,
        "decided_by_counts": stats.decided_by_counts,
        "max_queue_depth": stats.max_queue_depth,
        "throughput_calls_per_sec": round(stats.total_ingested / max(stats.elapsed_seconds, 1e-6), 1),
        "verify_log_ok": verify_res.ok,
        "audit_records": verify_res.total_records,
        "head_hash": verify_res.head_hash,
        "total_wall_seconds": round(total_s, 3),
    }
    print(json.dumps(summary, indent=2))
    return 0 if verify_res.ok else 1


def _cmd_verify_log(args: argparse.Namespace) -> int:
    res = verify_audit_log(args.audit_log, args.db if args.db.exists() else None)
    print(
        json.dumps(
            {
                "ok": res.ok,
                "total_records": res.total_records,
                "head_hash": res.head_hash,
                "errors": res.errors,
            },
            indent=2,
        )
    )
    return 0 if res.ok else 1


def main(argv: list[str] | None = None) -> int:
    """Dispatch CLI subcommands."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        return _cmd_run(args)
    if args.command == "verify-log":
        return _cmd_verify_log(args)
    if args.command == "bench":
        print("VoiceGuard bench stub (implemented in Phase 7).")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
