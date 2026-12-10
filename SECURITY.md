# Security Policy

## Supported versions

Security fixes are released for the latest `0.x` version on PyPI.

## Reporting a vulnerability

Please **do not open a public issue** for security problems.

Report it privately through
[GitHub's private vulnerability reporting](https://github.com/ilkerdevai/ragtriage/security/advisories/new).
Include the affected version, a description of the issue and, if possible, steps to reproduce.

You can expect an acknowledgement within a few days and a fix or mitigation plan as soon as
the issue is confirmed. You will be credited in the release notes unless you prefer otherwise.

## Scope notes

- ragtriage reads trace and corpus files you provide and does not execute them.
- The optional LLM judge sends questions, answers and retrieved context to the endpoint you
  configure. Do not point it at a provider you would not trust with that data.
- `ragtriage serve` has no authentication. Run it on a private network or behind your own
  gateway; `RAGTRIAGE_MAX_CASES` limits request size.
