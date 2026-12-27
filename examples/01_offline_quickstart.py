"""Offline quickstart: no camera, model download, or account.

Run it, then open the printed address:

    python examples/01_offline_quickstart.py

``streamlens demo`` starts the same application.
"""

from streamlens.demo import create_demo_app, seed_demo_sessions

app = create_demo_app()

if __name__ == "__main__":
    seed_demo_sessions(app)  # a recorded run and a replay that diverges at frame 120
    app.launch(demo_mode=True)
