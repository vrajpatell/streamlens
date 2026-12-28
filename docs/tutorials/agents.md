# Let an agent investigate sessions (MCP)

`streamlens mcp` gives an AI assistant read-only access to recorded sessions through the
[Model Context Protocol](https://modelcontextprotocol.io).

```bash
pip install "streamlens-ml[mcp]"
```

Add it to the assistant's configuration:

```json
{
  "mcpServers": {
    "streamlens": { "command": "streamlens", "args": ["mcp"] }
  }
}
```

Use `"args": ["mcp", "--store", "/path/to/sessions"]` for another session store.

## Tools

| Tool | Answers |
|---|---|
| `list_sessions` | Which sessions exist? |
| `inspect_session` | How was this session configured, on what hardware, with which notes? |
| `get_session_metrics` | How fast was it, how many frames were dropped? |
| `get_failed_events` | Which frames failed, and with what error? |
| `compare_runs` | How do two runs of the same inputs differ? |
| `find_first_divergence` | Where do they start to differ? |
| `investigate_regression` | What sets the changed frames apart, and what may be the cause? |
| `summarize_regressions` | Which replays of this session got worse? |
| `get_benchmark_results` | What did `streamlens benchmark` measure before? |

A useful prompt: *"Compare the replays of `demo-regression` and tell me where the worst one first
goes wrong and why."* `python examples/11_mcp_agent.py` runs that investigation step by step
without a language model.

## Limits

- The tools read one session store. There is no tool to run a model, execute a command, open a
  file, or change anything.
- Images and audio are never returned, only the fact that they were recorded.
- Outputs, error messages, notes, and file paths in tracebacks **are** returned, shortened. They
  go to whatever model your assistant uses, so do not connect a store that holds confidential
  outputs.
- Session names, notes, and outputs may contain text written by others. The server marks results
  as data, but an assistant can still be misled by it.
