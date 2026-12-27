"""HTTP and WebSocket server with the bundled dashboard."""

from streamlens.server.app import create_app
from streamlens.server.launcher import ServerHandle, launch

__all__ = ["ServerHandle", "create_app", "launch"]
