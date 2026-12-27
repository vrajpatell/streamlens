"""How an agent investigates a regression through the read-only MCP server.

    pip install "streamlens-ml[mcp]"
    python examples/11_mcp_agent.py

This script plays the agent: it starts ``streamlens mcp`` as a subprocess and calls the same
tools, in the same order, that a language model would. To use a real assistant, add this server
to its configuration:

    {"mcpServers": {"streamlens": {"command": "streamlens", "args": ["mcp"]}}}
"""

import asyncio
import json
import sys
import tempfile
from typing import Any

from mcp import Client, StdioServerParameters

from streamlens.demo import create_demo_app, seed_demo_sessions


async def investigate(store: str) -> dict[str, Any]:
    server = StdioServerParameters(
        command=sys.executable, args=["-m", "streamlens", "mcp", "--store", store]
    )
    async with Client(server) as client:

        async def ask(tool: str, **arguments: Any) -> dict[str, Any]:
            result = await client.call_tool(tool, arguments)
            if result.is_error:
                raise RuntimeError(result.content[0].text)
            return json.loads(result.content[0].text)

        listed = await ask("list_sessions")
        print(f"1. {listed['total']} sessions: {[s['name'] for s in listed['sessions']]}")
        baseline = next(s["id"] for s in listed["sessions"] if s["kind"] == "run")

        summary = await ask("summarize_regressions", baseline=baseline)
        worst = summary["results"][0]
        print(f"2. Worst replay: {worst['name']}: {worst['verdict']}, {worst['reasons']}")

        first = await ask("find_first_divergence", baseline=baseline, candidate=worst["candidate"])
        print(f"3. First divergence: frame {first['first']['seq']}, {first['first']['message']}")

        details = await ask("inspect_session", session=baseline)
        print(f"4. Notes on the baseline: {[n['text'] for n in details['annotations']]}")
        return {"summary": summary, "first": first}


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        seed_demo_sessions(create_demo_app(store=directory))
        asyncio.run(investigate(directory))
