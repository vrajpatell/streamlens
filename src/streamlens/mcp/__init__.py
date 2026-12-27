"""Read-only MCP server that lets coding agents inspect recorded runs.

Tools return numbers, labels, and shortened text. They never return images or audio, never
write, and only see the session store the server was started with.
"""

from streamlens.mcp.server import create_server, serve
from streamlens.mcp.tools import Inspector

__all__ = ["Inspector", "create_server", "serve"]
