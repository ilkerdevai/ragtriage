"""ragtriage: find out why your RAG pipeline answered wrong."""

from .causes import ALL_CAUSES, Cause
from .corpus import Corpus
from .diagnose import Config, Report, diagnose_case, triage
from .io import load_cases, load_chunks
from .judge import LLMJudge
from .models import Case, Chunk, Diagnosis
from .recorder import TraceRecorder, export_corpus

__version__ = "0.1.3"

__all__ = [
    "ALL_CAUSES",
    "Case",
    "Cause",
    "Chunk",
    "Config",
    "Corpus",
    "Diagnosis",
    "LLMJudge",
    "Report",
    "TraceRecorder",
    "diagnose_case",
    "export_corpus",
    "load_cases",
    "load_chunks",
    "triage",
]
