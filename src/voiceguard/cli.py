"""CLI entrypoint for VoiceGuard."""

from __future__ import annotations

import argparse
import sys

from voiceguard import __version__


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI parser for VoiceGuard commands."""
    parser = argparse.ArgumentParser(
        prog="voiceguard",
        description="VoiceGuard: AI Voice Agent Safety & Invariant Verification",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("run", help="Run end-to-end verification pipeline on sample data")
    sub.add_parser("bench", help="Run 100k held-out benchmark and save results/")
    sub.add_parser("verify-log", help="Verify hash-chained audit log integrity")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Dispatch CLI subcommands."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        print(f"VoiceGuard v{__version__} scaffold OK (Phase 0 stub run).")
        return 0
    if args.command == "bench":
        print("VoiceGuard bench stub (implemented in Phase 7).")
        return 0
    if args.command == "verify-log":
        print("VoiceGuard verify-log stub (implemented in Phase 5).")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
