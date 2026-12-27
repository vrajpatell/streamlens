"""Camera over WebRTC with FastRTC, instead of the built-in WebSocket.

    pip install "streamlens-ml[webrtc]"
    python examples/10_webrtc.py

This works on one machine or local network. A hosted server also needs a TURN relay; see
``streamlens.integrations.fastrtc.rtc_configuration``.
"""

from streamlens.demo import create_demo_app
from streamlens.integrations.fastrtc import create_stream

app = create_demo_app()
stream = create_stream(app, "shapes-baseline", max_seconds=300)

if __name__ == "__main__":
    stream.ui.launch(server_name="127.0.0.1", server_port=7862)
