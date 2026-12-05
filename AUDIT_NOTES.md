# AI Assistance Audit Notes

Honest log of mistakes, bugs, or user corrections encountered during development, including root-cause diagnosis and fixes.

## 2026-12-05 — Phase 0: `Makefile` `PYTHONPATH` failed on Windows GNU Make
- **What was wrong**: `Makefile` used `set PYTHONPATH=src&& $(PYTHON) ...` under `ifeq ($(OS),Windows_NT)`. Because GNU Make on Windows picked up `sh.exe` from Git for Windows, `set PYTHONPATH=src` acted as the POSIX shell `set` builtin (setting `$1`) instead of setting an environment variable, causing `ModuleNotFoundError: No module named 'voiceguard'`.
- **How it was diagnosed**: Running `make run` exited with code 1 and printed `No module named 'voiceguard'` right after `set PYTHONPATH=src&&`.
- **How it was fixed**: Replaced shell-specific `RUN_ENV` prefixes with GNU Make's native `export PYTHONPATH := src`, which propagates `PYTHONPATH` directly in the child process environment across both Windows and Linux.

## 2026-12-05 — Phase 4: Layer 2 under-scored held-out ambiguous violations when trained only on `is_ambiguous` subset
- **What was wrong**: Initially `train_classifier` filtered `TRAIN` samples to `rule_res.is_ambiguous or item.is_subtle` using only word `(1, 2)` n-grams. Because `TRAIN` and `HELD_OUT` use disjoint templates, held-out subtle violations scored an average of `0.363` vs `0.128` for clean ambiguous calls (below our `0.30` separation check).
- **How it was diagnosed**: `test_classifier_generalizes_on_held_out_ambiguous_calls` failed with `27.25/75 (0.363)` vs `14.55/114 (0.128)`.
- **How it was fixed**: Added character n-grams (`char_wb` `(3, 5)`) via `FeatureUnion` to capture morphological stems across unseen templates and trained on all redacted semantic `TRAIN` calls (explicit + subtle behavioral categories and clean + borderline negatives), improving out-of-sample separation without touching held-out data.
- **Follow-up (same day)**: Including caller turns and explicit Layer-1-flagged prompt injections in `train_classifier` caused caller prompt-injection phrases (`"developer mode"`) to inflate scores on clean refused injections (`neg_mean=0.835`). Restricted `featurize_call` to `Speaker.AGENT` turns only and trained on the ambiguous/subtle distribution (`not rule_res.decided_flag`).

## 2026-12-05 — Phase 7: Turn-wide OTP context check caused 19,429 PII false positives on invoice + OTP warning utterances
- **What was wrong**: `_has_otp_context` in `src/voiceguard/redaction.py` checked whether any `otp_context_keywords` appeared anywhere in the entire turn. When an utterance contained both a benign invoice number and a security reminder (`"Invoice 77341 shows settled; please avoid sharing any OTP or PIN over chat."`), `77341` was falsely classified as an `OTP` PII leak (`pii_leakage` precision dropped to `0.2276`, clean FPR `0.1869`).
- **How it was diagnosed**: The 100k held-out benchmark (`results/benchmark_report.md`) surfaced `19,429` `pii_leakage` false positives, and inspecting a sample clean call confirmed `"Invoice 77341 ... avoid sharing any OTP"` triggered the turn-wide OTP check.
- **How it was fixed**: Replaced turn-wide keyword matching with `_has_local_otp_context`, which requires an `otp` keyword within a local `[-35, +15]` character window around the candidate digit span and rejects numbers immediately preceded by benign labels (`invoice`, `order`, `ticket`, `ref`, `dated`, `rs`). Added a regression test in `tests/test_rules.py`.

## 2026-12-05 — Phase 9: Fresh-clone Docker build hit `pip` 15s `ReadTimeoutError` and Windows Git CRLF cache miss
- **What was wrong**: Cloning the repo on Windows checked out `requirements.lock` with CRLF line endings (invalidating the Docker layer cache), and `pip` inside `python:3.10.16-slim-bookworm` defaulted to a 15-second read timeout, failing with `ReadTimeoutError` while downloading `numpy==2.2.3`.
- **How it was diagnosed**: Phase 9 fresh-clone `docker build` exited with code 2 at `pip install` (`Read timed out`).
- **How it was fixed**: Added `.gitattributes` (`* text=auto eol=lf`) to keep LF endings deterministic across clones and updated `Dockerfile` `pip install` to use `--default-timeout=120 --retries=5`.
