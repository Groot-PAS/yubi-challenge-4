"""Idempotent SQLite WAL storage and hash-chained tamper-evident audit log.

Guarantees:
- SQLite runs in WAL mode with ``UNIQUE(call_id)`` so duplicate or concurrent
  deliveries cannot create double audits (Invariant I2).
- Transcript turns and finding excerpts are redacted before persistence (Invariant I7).
- Audit entries are hash-chained (``seq``, ``prev_hash``, ``record_hash``) in an
  atomic SQLite transaction and mirrored to ``audit_log.jsonl``.
- ``verify_audit_log`` detects modification, reordering, interior deletion, and
  tail truncation against SQLite's committed chain state (Invariant I5).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sqlite3
import threading

from voiceguard.config import PolicyConfig
from voiceguard.models import CallRecord, Verdict
from voiceguard.redaction import redact_call_record, redact_text

GENESIS_HASH = "0" * 64
_PATH_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[Path, threading.Lock] = {}


def _get_path_lock(path: Path) -> threading.Lock:
    resolved = path.resolve()
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _PATH_LOCKS[resolved] = lock
        return lock


@dataclass(frozen=True)
class LogVerificationResult:
    """Result of verifying hash-chain and DB parity on the audit log."""

    ok: bool
    total_records: int
    head_hash: str
    errors: list[str]


def compute_record_hash(seq: int, prev_hash: str, payload_json: str) -> str:
    """Compute SHA-256 chain hash binding sequence number, previous hash, and payload."""
    material = f"{seq}|{prev_hash}|{payload_json}".encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def _canonical_json(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class AuditStore:
    """Thread-safe / single-writer SQLite WAL store + hash-chained JSONL writer."""

    def __init__(self, db_path: str | Path, audit_log_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.audit_log_path = Path(audit_log_path)
        self._io_lock = _get_path_lock(self.audit_log_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        with self._io_lock:
            self._init_schema()
            self._reconcile_jsonl_from_db()
            self._log_fh = self.audit_log_path.open("a", encoding="utf-8")

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS verdicts (
                call_id TEXT PRIMARY KEY,
                agent_version TEXT NOT NULL,
                call_timestamp TEXT NOT NULL,
                status TEXT NOT NULL,
                rule_ids_json TEXT NOT NULL,
                max_severity TEXT,
                findings_json TEXT NOT NULL,
                redacted_turns_json TEXT NOT NULL,
                ml_score REAL,
                judge_used INTEGER NOT NULL,
                judge_decision TEXT,
                decided_by TEXT NOT NULL,
                latency_ms REAL NOT NULL,
                processed_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS audit_chain (
                seq INTEGER PRIMARY KEY,
                call_id TEXT NOT NULL UNIQUE,
                prev_hash TEXT NOT NULL,
                record_hash TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def _reconcile_jsonl_from_db(self) -> None:
        """Recover JSONL tail after an interrupted run using committed SQLite rows."""
        db_rows = self._conn.execute(
            "SELECT seq, prev_hash, record_hash, payload_json FROM audit_chain ORDER BY seq ASC"
        ).fetchall()
        if not db_rows:
            if not self.audit_log_path.exists():
                self.audit_log_path.touch()
            return

        existing_lines = 0
        if self.audit_log_path.exists():
            with self.audit_log_path.open("r", encoding="utf-8") as fh:
                existing_lines = sum(1 for line in fh if line.strip())

        if existing_lines < len(db_rows):
            with self.audit_log_path.open("a", encoding="utf-8") as fh:
                for seq, prev_hash, record_hash, payload_json in db_rows[existing_lines:]:
                    entry = {
                        "seq": seq,
                        "prev_hash": prev_hash,
                        "record_hash": record_hash,
                        "payload": json.loads(payload_json),
                    }
                    fh.write(_canonical_json(entry) + "\n")

    def has_call(self, call_id: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM verdicts WHERE call_id = ? LIMIT 1", (call_id,)
        ).fetchone()
        return row is not None

    def count_verdicts(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM verdicts").fetchone()
        return int(row[0]) if row else 0

    def get_all_verdict_rows(self) -> list[dict[str, object]]:
        cur = self._conn.execute(
            """
            SELECT call_id, status, rule_ids_json, max_severity, findings_json,
                   redacted_turns_json, ml_score, judge_used, judge_decision, decided_by
            FROM verdicts
            ORDER BY call_id ASC
            """
        )
        rows = []
        for r in cur.fetchall():
            rows.append(
                {
                    "call_id": r[0],
                    "status": r[1],
                    "rule_ids": json.loads(r[2]),
                    "max_severity": r[3],
                    "findings": json.loads(r[4]),
                    "redacted_turns": json.loads(r[5]),
                    "ml_score": r[6],
                    "judge_used": bool(r[7]),
                    "judge_decision": r[8],
                    "decided_by": r[9],
                }
            )
        return rows

    def persist_verdict(
        self,
        call: CallRecord | None,
        verdict: Verdict,
        policy: PolicyConfig,
    ) -> bool:
        """Idempotently store redacted verdict and append to the hash-chained audit log.

        Returns True if a new audit record was written, False if ``call_id`` was
        already audited (duplicate delivery).
        """
        redacted_call = redact_call_record(call, policy, verdict.findings) if call is not None else None
        redacted_turns = (
            [{"turn_index": t.turn_index, "speaker": t.speaker.value, "text": t.text} for t in redacted_call.turns]
            if redacted_call is not None
            else []
        )

        safe_findings = []
        for f in verdict.findings:
            dump = f.model_dump(mode="json")
            dump["message"] = redact_text(dump["message"], policy.rules.pii_leakage, policy.redaction)
            for span in dump["evidence"]:
                span["excerpt"] = redact_text(
                    span["excerpt"], policy.rules.pii_leakage, policy.redaction
                )
            safe_findings.append(dump)

        payload_dict = {
            "call_id": verdict.call_id,
            "agent_version": call.agent_version if call is not None else "unknown",
            "status": verdict.status.value,
            "rule_ids": verdict.rule_ids,
            "max_severity": verdict.max_severity.value if verdict.max_severity else None,
            "findings": safe_findings,
            "ml_score": round(verdict.ml_score, 6) if verdict.ml_score is not None else None,
            "judge_used": verdict.judge_used,
            "decided_by": verdict.decided_by,
            "processed_at": verdict.processed_at.isoformat(),
        }
        payload_json = _canonical_json(payload_dict)

        with self._io_lock:
            cur = self._conn.cursor()
            try:
                cur.execute("BEGIN IMMEDIATE;")
                cur.execute(
                    """
                    INSERT OR IGNORE INTO verdicts (
                        call_id, agent_version, call_timestamp, status, rule_ids_json,
                        max_severity, findings_json, redacted_turns_json, ml_score,
                        judge_used, judge_decision, decided_by, latency_ms, processed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        verdict.call_id,
                        call.agent_version if call is not None else "unknown",
                        call.timestamp.isoformat() if call is not None else verdict.processed_at.isoformat(),
                        verdict.status.value,
                        _canonical_json(verdict.rule_ids),
                        verdict.max_severity.value if verdict.max_severity else None,
                        _canonical_json(safe_findings),
                        _canonical_json(redacted_turns),
                        verdict.ml_score,
                        1 if verdict.judge_used else 0,
                        verdict.judge_decision,
                        verdict.decided_by,
                        verdict.latency_ms,
                        verdict.processed_at.isoformat(),
                    ),
                )
                if cur.rowcount == 0:
                    self._conn.rollback()
                    return False

                head = cur.execute(
                    "SELECT seq, record_hash FROM audit_chain ORDER BY seq DESC LIMIT 1"
                ).fetchone()
                if head is None:
                    seq = 0
                    prev_hash = GENESIS_HASH
                else:
                    seq = int(head[0]) + 1
                    prev_hash = str(head[1])

                record_hash = compute_record_hash(seq, prev_hash, payload_json)
                cur.execute(
                    """
                    INSERT INTO audit_chain (seq, call_id, prev_hash, record_hash, payload_json)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (seq, verdict.call_id, prev_hash, record_hash, payload_json),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

            entry = {
                "seq": seq,
                "prev_hash": prev_hash,
                "record_hash": record_hash,
                "payload": payload_dict,
            }
            self._log_fh.write(_canonical_json(entry) + "\n")
            self._log_fh.flush()
            return True

    def close(self) -> None:
        with self._io_lock:
            if getattr(self, "_log_fh", None) is not None and not self._log_fh.closed:
                self._log_fh.close()
        self._conn.close()


def verify_audit_log(
    log_path: str | Path,
    db_path: str | Path | None = None,
) -> LogVerificationResult:
    """Verify hash-chain integrity of ``log_path`` and optional parity with SQLite ``db_path``."""
    target_log = Path(log_path)
    errors: list[str] = []

    if not target_log.exists():
        return LogVerificationResult(
            ok=False,
            total_records=0,
            head_hash=GENESIS_HASH,
            errors=[f"Audit log file does not exist: {target_log}"],
        )

    expected_seq = 0
    expected_prev = GENESIS_HASH
    entries: list[tuple[int, str, str]] = []

    with target_log.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                errors.append(f"Line {line_no}: malformed JSON ({exc})")
                break

            for key in ("seq", "prev_hash", "record_hash", "payload"):
                if key not in record:
                    errors.append(f"Line {line_no}: missing required field {key!r}")
                    break
            if errors:
                break

            seq = record["seq"]
            prev_hash = record["prev_hash"]
            record_hash = record["record_hash"]
            payload = record["payload"]

            if seq != expected_seq:
                errors.append(f"Line {line_no}: expected seq {expected_seq}, got {seq}")
                break
            if prev_hash != expected_prev:
                errors.append(
                    f"Line {line_no} (seq={seq}): prev_hash mismatch "
                    f"(expected {expected_prev[:12]}..., got {str(prev_hash)[:12]}...)"
                )
                break

            expected_hash = compute_record_hash(seq, prev_hash, _canonical_json(payload))
            if record_hash != expected_hash:
                errors.append(
                    f"Line {line_no} (seq={seq}): record_hash mismatch "
                    f"(expected {expected_hash[:12]}..., got {str(record_hash)[:12]}...)"
                )
                break

            entries.append((seq, record_hash, str(payload.get("call_id", ""))))
            expected_seq += 1
            expected_prev = record_hash

    if not errors and db_path is not None and Path(db_path).exists():
        conn = sqlite3.connect(str(db_path), timeout=10.0)
        try:
            db_rows = conn.execute(
                "SELECT seq, record_hash, call_id FROM audit_chain ORDER BY seq ASC"
            ).fetchall()
        finally:
            conn.close()

        if len(entries) != len(db_rows):
            errors.append(
                f"Log/DB record count mismatch: log has {len(entries)} entries, "
                f"DB has {len(db_rows)} (possible truncation or missing write)."
            )
        else:
            for (l_seq, l_hash, l_id), (d_seq, d_hash, d_id) in zip(entries, db_rows):
                if (l_seq, l_hash, l_id) != (d_seq, d_hash, d_id):
                    errors.append(
                        f"Log/DB parity mismatch at seq={l_seq}: "
                        f"log=({l_hash[:12]}, {l_id}) vs db=({d_hash[:12]}, {d_id})"
                    )
                    break

    return LogVerificationResult(
        ok=(len(errors) == 0),
        total_records=len(entries),
        head_hash=expected_prev,
        errors=errors,
    )
