# Contributing to ragtriage

Thanks for helping make RAG failures easier to fix.

## Development setup

```bash
git clone https://github.com/ilkerdevai/ragtriage
cd ragtriage
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## How pull requests are merged

`main` is protected. A pull request can only be merged after the CI checks pass and the
maintainer approves it. Workflows from first-time and outside contributors run only after the
maintainer approves them.

## Before you open a pull request

```bash
ruff check . && ruff format --check .
mypy
pytest
```

All three run in CI on Linux, macOS and Windows.

## Reporting a misdiagnosis

The most valuable contribution is a case ragtriage gets wrong. Please include:

1. The trace (question, answer, expected answer, retrieved chunks), anonymised if needed.
2. The relevant corpus chunks.
3. What ragtriage said, and what you believe the real root cause is.

A failing test in `tests/test_diagnose.py` is even better.

## Adding a root cause

1. Define it in `src/ragtriage/causes.py` with a stage, a one-line summary and concrete fixes.
2. Add the decision rule in `src/ragtriage/diagnose.py`, with an explanation that names the chunks involved.
3. Add a demo case to `src/ragtriage/demo/` and update the expected mapping in the tests.
4. Document it in the README table and `skills/diagnose-rag/references/fix-playbook.md`.

## Releasing

1. Bump `__version__` in `src/ragtriage/__init__.py` and add a `CHANGELOG.md` entry.
2. Publish a GitHub release tagged `vX.Y.Z`. The release workflow attaches the Claude skill zip,
   pushes the Docker image to GHCR and, when the repository variable `PUBLISH_TO_PYPI` is `true`,
   publishes to PyPI through trusted publishing.
3. Tick "Publish this Action to the GitHub Marketplace" on the release, then move the major tag:
   `git tag -f v0 vX.Y.Z && git push -f origin v0`.
