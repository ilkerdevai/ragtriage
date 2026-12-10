from pathlib import Path

import pytest

DEMO = Path(__file__).resolve().parents[1] / "src" / "ragtriage" / "demo"


@pytest.fixture
def demo_traces() -> Path:
    return DEMO / "traces.jsonl"


@pytest.fixture
def demo_corpus() -> Path:
    return DEMO / "corpus.jsonl"
