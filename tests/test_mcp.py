import asyncio
import json

import pytest

pytest.importorskip("mcp")
from ragtriage import mcp_server


def test_tools_are_registered():
    tools = asyncio.run(mcp_server.server.list_tools())
    names = {t.name for t in tools}
    assert names == {"triage_file", "triage_cases", "trace_format", "list_root_causes"}


def test_triage_file(demo_traces, demo_corpus):
    md = mcp_server.triage_file(str(demo_traces), str(demo_corpus))
    assert "Evidence split across chunks" in md
    data = json.loads(mcp_server.triage_file(str(demo_traces), format="json"))
    assert data["summary"]["total"] == 12


def test_triage_cases_and_errors():
    md = mcp_server.triage_cases(
        [
            {
                "question": "Trial?",
                "answer": "30 days",
                "expected_answer": "14 days",
                "retrieved": ["The trial lasts 14 days."],
            }
        ]
    )
    assert "Misread evidence" in md or "Unsupported answer" in md
    assert mcp_server.triage_cases([{"answer": "x"}]).startswith("Error:")
    assert mcp_server.triage_file("/nope/traces.jsonl").startswith("Error:")


def test_reference_tools():
    assert "expected_answer" in mcp_server.trace_format()
    assert "Vocabulary mismatch" in mcp_server.list_root_causes()


def test_stdio_handshake():
    """Start `ragtriage mcp` as a real subprocess and call a tool over stdio."""
    import sys

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def run():
        params = StdioServerParameters(command=sys.executable, args=["-m", "ragtriage", "mcp"])
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool("trace_format", {})
            return result.content[0].text

    assert "expected_answer" in asyncio.run(run())
