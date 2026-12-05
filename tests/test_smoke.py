"""Smoke tests verifying package metadata and CLI end-to-end invocation."""

import json
from pathlib import Path

from voiceguard import __version__
from voiceguard.cli import main


def test_version_defined() -> None:
    assert __version__ == "0.1.0"


def test_cli_run_and_verify_log(tmp_path: Path, capsys) -> None:
    db = tmp_path / "vg.db"
    log = tmp_path / "audit.jsonl"
    model = tmp_path / "clf.joblib"

    code = main(
        [
            "run",
            "--num-calls",
            "50",
            "--db",
            str(db),
            "--audit-log",
            str(log),
            "--model-path",
            str(model),
        ]
    )
    out = json.loads(capsys.readouterr().out)
    assert code == 0
    assert out["newly_audited"] == 50
    assert out["verify_log_ok"] is True

    v_code = main(["verify-log", "--audit-log", str(log), "--db", str(db)])
    v_out = json.loads(capsys.readouterr().out)
    assert v_code == 0
    assert v_out["ok"] is True
    assert v_out["total_records"] == 50
