"""Phase 0 smoke tests verifying package import and CLI stub."""

from voiceguard import __version__
from voiceguard.cli import main


def test_version_defined() -> None:
    assert __version__ == "0.1.0"


def test_cli_run_stub(capsys) -> None:
    code = main(["run"])
    captured = capsys.readouterr()
    assert code == 0
    assert "VoiceGuard" in captured.out
