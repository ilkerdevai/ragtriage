"""Optional LLM judge for free-form answers.

ragtriage works without any model. When expected answers are long or
paraphrased, an LLM judge decides correctness and grounding more reliably
than token overlap. Any OpenAI-compatible endpoint works: OpenAI, Azure,
OpenRouter, vLLM, LM Studio or a local Ollama server.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol

PROMPT = """You are grading one answer from a retrieval-augmented QA system.

Question:
{question}

Reference answer:
{expected}

Retrieved context:
{context}

System answer:
{answer}

Decide two things:
1. correct: does the system answer convey the same facts as the reference answer? Ignore wording and extra politeness.
2. grounded: is every factual claim in the system answer supported by the retrieved context?

Reply with JSON only: {{"correct": true|false, "grounded": true|false, "reason": "<one sentence>"}}"""


@dataclass
class Verdict:
    correct: bool | None
    grounded: bool | None
    reason: str = ""


class Judge(Protocol):
    def judge(self, question: str, answer: str, expected: str | None, context: str) -> Verdict: ...


class JudgeError(RuntimeError):
    pass


class LLMJudge:
    """Grades answers through an OpenAI-compatible ``/chat/completions`` endpoint."""

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 60.0,
        max_context_chars: int = 12000,
    ) -> None:
        self.model = model
        self.base_url = (
            base_url
            or os.environ.get("RAGTRIAGE_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        self.api_key = api_key or os.environ.get("RAGTRIAGE_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        self.timeout = timeout
        self.max_context_chars = max_context_chars

    def judge(self, question: str, answer: str, expected: str | None, context: str) -> Verdict:
        prompt = PROMPT.format(
            question=question,
            expected=expected or "(none given)",
            context=context[: self.max_context_chars] or "(empty)",
            answer=answer or "(empty)",
        )
        body = json.dumps(
            {"model": self.model, "temperature": 0, "messages": [{"role": "user", "content": prompt}]}
        ).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(f"{self.base_url}/chat/completions", data=body, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.load(response)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise JudgeError(f"judge request failed: {exc}") from exc
        try:
            text = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise JudgeError(f"unexpected judge response: {payload!r:.200}") from exc
        return parse_verdict(text)


def parse_verdict(text: str) -> Verdict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise JudgeError(f"judge did not return JSON: {text!r:.200}")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise JudgeError(f"judge returned invalid JSON: {text!r:.200}") from exc
    return Verdict(
        correct=_bool(data.get("correct")),
        grounded=_bool(data.get("grounded")),
        reason=str(data.get("reason", "")),
    )


def _bool(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in {"true", "false"}:
        return value.lower() == "true"
    return None
