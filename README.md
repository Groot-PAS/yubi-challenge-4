# VoiceGuard — AI Voice Agent Safety & Invariant Verification

> Phase 0 scaffold. Full documentation, architecture diagram, and invariant table will be completed in Phase 8.

## Quick Start

```bash
make run
```

## Run Tests

```bash
make test
```

## Repository Layout

- `src/` — VoiceGuard source code
- `tests/` — Unit, property, and invariant tests
- `Dockerfile` — Reproducible non-root container built from pinned lockfile
- `Makefile` — Entrypoints (`run`, `test`, `bench`, `verify-log`, `docker-run`)
- `SUBMISSION.md` — Challenge submission write-up (<= 800 words)
