import io
import json

import pytest

from ragtriage import judge as judge_mod
from ragtriage.judge import JudgeError, LLMJudge, parse_verdict


def test_parse_verdict_tolerates_wrapping():
    v = parse_verdict('Sure! ```json\n{"correct": true, "grounded": "false", "reason": "ok"}\n```')
    assert (v.correct, v.grounded, v.reason) == (True, False, "ok")
    with pytest.raises(JudgeError):
        parse_verdict("no json here")


def test_llm_judge_calls_openai_compatible_api(monkeypatch):
    seen = {}

    def fake_urlopen(request, timeout):
        seen["url"] = request.full_url
        seen["auth"] = request.headers.get("Authorization")
        seen["body"] = json.loads(request.data)
        reply = {"choices": [{"message": {"content": '{"correct": false, "grounded": true, "reason": "r"}'}}]}
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(judge_mod.urllib.request, "urlopen", fake_urlopen)
    j = LLMJudge("my-model", base_url="http://localhost:11434/v1/", api_key="k")
    v = j.judge("Q", "A", "E", "ctx")
    assert v.correct is False and v.grounded is True
    assert seen["url"] == "http://localhost:11434/v1/chat/completions"
    assert seen["auth"] == "Bearer k"
    assert seen["body"]["model"] == "my-model" and seen["body"]["temperature"] == 0


def test_llm_judge_wraps_errors(monkeypatch):
    def boom(request, timeout):
        raise judge_mod.urllib.error.URLError("down")

    monkeypatch.setattr(judge_mod.urllib.request, "urlopen", boom)
    with pytest.raises(JudgeError, match="failed"):
        LLMJudge("m", base_url="http://x").judge("Q", "A", "E", "c")

    monkeypatch.setattr(judge_mod.urllib.request, "urlopen", lambda r, timeout: io.BytesIO(b'{"weird": 1}'))
    with pytest.raises(JudgeError, match="unexpected"):
        LLMJudge("m", base_url="http://x").judge("Q", "A", "E", "c")
