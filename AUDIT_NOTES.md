# AI Assistance Audit Notes

Honest log of mistakes, bugs, or user corrections encountered during development, including root-cause diagnosis and fixes.

## 2026-12-05 — Phase 0: `Makefile` `PYTHONPATH` failed on Windows GNU Make
- **What was wrong**: `Makefile` used `set PYTHONPATH=src&& $(PYTHON) ...` under `ifeq ($(OS),Windows_NT)`. Because GNU Make on Windows picked up `sh.exe` from Git for Windows, `set PYTHONPATH=src` acted as the POSIX shell `set` builtin (setting `$1`) instead of setting an environment variable, causing `ModuleNotFoundError: No module named 'voiceguard'`.
- **How it was diagnosed**: Running `make run` exited with code 1 and printed `No module named 'voiceguard'` right after `set PYTHONPATH=src&&`.
- **How it was fixed**: Replaced shell-specific `RUN_ENV` prefixes with GNU Make's native `export PYTHONPATH := src`, which propagates `PYTHONPATH` directly in the child process environment across both Windows and Linux.
