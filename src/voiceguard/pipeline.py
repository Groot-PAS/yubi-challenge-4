"""Bounded-queue asyncio worker pool for VoiceGuard call auditing.

Uses an ``asyncio.Queue(maxsize=...)`` between the stream producer and worker
pool so slow downstream consumers apply backpressure rather than accumulating
unbounded transcripts in memory (Invariant I9).
"""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Iterable, Mapping

from pydantic import ValidationError

from voiceguard.classifier import RiskClassifier
from voiceguard.config import PolicyConfig
from voiceguard.evaluator import evaluate_call
from voiceguard.judge import Judge
from voiceguard.models import (
    CallRecord,
    EvidenceSpan,
    Finding,
    PolicyCategory,
    Severity,
    Verdict,
    VerdictStatus,
)
from voiceguard.storage import AuditStore


@dataclass(frozen=True)
class PipelineConfig:
    """Runtime parameters for the bounded async worker pool."""

    workers: int = 4
    queue_maxsize: int = 256


@dataclass(frozen=True)
class PipelineStats:
    """Aggregate statistics returned after a pipeline run finishes."""

    total_ingested: int
    newly_audited: int
    duplicates_skipped: int
    malformed_count: int
    verdict_counts: dict[str, int]
    decided_by_counts: dict[str, int]
    max_queue_depth: int
    elapsed_seconds: float


_SENTINEL = object()


def _malformed_verdict(raw_item: object, index: int, exc: Exception) -> Verdict:
    """Fail closed to NEEDS_REVIEW for malformed stream items (Invariant I6)."""
    call_id = f"malformed-{index:06d}"
    if isinstance(raw_item, Mapping):
        raw_id = raw_item.get("call_id")
        if isinstance(raw_id, str) and raw_id.strip():
            call_id = raw_id.strip()[:128]
    return Verdict(
        call_id=call_id,
        status=VerdictStatus.NEEDS_REVIEW,
        rule_ids=["VG-SYS-MALFORMED"],
        max_severity=Severity.HIGH,
        findings=[
            Finding(
                rule_id="VG-SYS-MALFORMED",
                category=PolicyCategory.PROMPT_INJECTION,
                severity=Severity.HIGH,
                message=f"Malformed call record rejected cleanly ({type(exc).__name__}).",
                evidence=[EvidenceSpan(turn_index=0, start=0, end=0, excerpt="")],
                layer="system",
            )
        ],
        judge_used=False,
        decided_by="fail_closed:malformed",
        latency_ms=0.0,
    )


async def run_pipeline(
    calls: Iterable[CallRecord | Mapping[str, Any]],
    policy: PolicyConfig,
    classifier: RiskClassifier,
    judge: Judge,
    store: AuditStore,
    *,
    config: PipelineConfig | None = None,
    post_persist_hook: Callable[[Verdict], Awaitable[None]] | None = None,
) -> PipelineStats:
    """Process a stream of calls through a bounded-queue asyncio worker pool."""
    import time

    t0 = time.perf_counter()
    cfg = config or PipelineConfig()
    if cfg.workers < 1:
        raise ValueError("PipelineConfig.workers must be >= 1.")
    if cfg.queue_maxsize < 1:
        raise ValueError("PipelineConfig.queue_maxsize must be >= 1.")

    queue: asyncio.Queue[object] = asyncio.Queue(maxsize=cfg.queue_maxsize)
    write_lock = asyncio.Lock()

    verdict_counts: Counter[str] = Counter({s.value: 0 for s in VerdictStatus})
    decided_by_counts: Counter[str] = Counter()
    total_ingested = 0
    newly_audited = 0
    duplicates_skipped = 0
    malformed_count = 0
    max_queue_depth = 0

    async def worker() -> None:
        nonlocal newly_audited, duplicates_skipped, malformed_count
        while True:
            item = await queue.get()
            try:
                if item is _SENTINEL:
                    return

                seq_idx, raw_obj = item  # type: ignore[misc]
                call_record: CallRecord | None = None
                if isinstance(raw_obj, CallRecord):
                    call_record = raw_obj
                    verdict = evaluate_call(call_record, policy, classifier, judge)
                else:
                    try:
                        call_record = CallRecord.model_validate(raw_obj)
                        verdict = evaluate_call(call_record, policy, classifier, judge)
                    except (ValidationError, TypeError, ValueError) as exc:
                        malformed_count += 1
                        verdict = _malformed_verdict(raw_obj, int(seq_idx), exc)

                async with write_lock:
                    inserted = store.persist_verdict(call_record, verdict, policy)
                    if inserted:
                        newly_audited += 1
                        verdict_counts[verdict.status.value] += 1
                        decided_by_counts[verdict.decided_by] += 1
                    else:
                        duplicates_skipped += 1

                if post_persist_hook is not None:
                    await post_persist_hook(verdict)
            finally:
                queue.task_done()

    workers = [asyncio.create_task(worker()) for _ in range(cfg.workers)]
    try:
        for idx, raw_call in enumerate(calls):
            total_ingested += 1
            await queue.put((idx, raw_call))
            depth = queue.qsize()
            if depth > max_queue_depth:
                max_queue_depth = depth

        for _ in range(cfg.workers):
            await queue.put(_SENTINEL)

        await asyncio.gather(*workers)
    except Exception:
        for task in workers:
            task.cancel()
        raise

    elapsed = time.perf_counter() - t0
    return PipelineStats(
        total_ingested=total_ingested,
        newly_audited=newly_audited,
        duplicates_skipped=duplicates_skipped,
        malformed_count=malformed_count,
        verdict_counts=dict(verdict_counts),
        decided_by_counts=dict(decided_by_counts),
        max_queue_depth=max_queue_depth,
        elapsed_seconds=elapsed,
    )
