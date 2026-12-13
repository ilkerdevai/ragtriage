# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed
- More common refusal phrasings are recognised as refusals ("I don't have information about that", "I do not have access to that information", "The documents don't say", "I couldn't locate anything"), so a refused answer is no longer misread as a wrong one.

## [0.1.4] - 2026-12-11

### Changed
- README renders fully on PyPI: absolute links, and the decision-tree diagram is now an image.
- Example HTML report is hosted on GitHub Pages.
- Added a code of conduct, security policy, pull request template, issue template config and Dependabot.

## [0.1.3] - 2026-12-11

### Fixed
- `action.yml` is valid YAML again. 0.1.2's Action metadata could not be parsed; the Python package was unaffected.

## [0.1.2] - 2026-12-11

### Fixed
- GitHub Action description now fits the Marketplace's 125-character limit.

## [0.1.1] - 2026-12-11

### Fixed
- Reports no longer crash on Windows consoles and pipes that use a legacy code page.

### Changed
- Clearer GitHub Action description for Marketplace search; `@v0` tag follows the latest 0.x release.

## [0.1.0] - 2026-12-11

### Added
- Root-cause diagnosis for wrong RAG answers across ingestion, chunking, retrieval, ranking and generation.
- Corpus-aware analysis: missing evidence, chunk-boundary splits and BM25-backed retrieval checks.
- CLI with terminal, Markdown, JSON and HTML reports, `--fail-under` for CI and a built-in demo.
- Python API (`triage`, `TraceRecorder`, `export_corpus`) that reads RAGAS, LangChain and LlamaIndex data.
- Optional LLM judge for any OpenAI-compatible endpoint.
- HTTP API (`ragtriage serve`) and Dockerfile.
- MCP server (`ragtriage mcp`), Claude skill and Claude Code plugin.
- GitHub Action with job summary, outputs and accuracy gate.

[0.1.4]: https://github.com/ilkerdevai/ragtriage/releases/tag/v0.1.4
[0.1.3]: https://github.com/ilkerdevai/ragtriage/releases/tag/v0.1.3
[0.1.2]: https://github.com/ilkerdevai/ragtriage/releases/tag/v0.1.2
[0.1.1]: https://github.com/ilkerdevai/ragtriage/releases/tag/v0.1.1
[0.1.0]: https://github.com/ilkerdevai/ragtriage/releases/tag/v0.1.0
