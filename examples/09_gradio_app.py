"""Add StreamLens panels to a Gradio interface, inside an existing FastAPI application.

pip install "streamlens-ml[gradio]"
python examples/09_gradio_app.py
"""

from fastapi import FastAPI

from streamlens.demo import create_demo_app, seed_demo_sessions
from streamlens.integrations.gradio import mount

app = create_demo_app()
server = FastAPI()


@server.get("/")
def home() -> dict[str, str]:
    """A route of the host application; StreamLens does not touch it."""
    return {"message": "The StreamLens interface is at /streamlens"}


mount(app, server, path="/streamlens")

if __name__ == "__main__":
    import uvicorn

    seed_demo_sessions(app)
    uvicorn.run(server, host="127.0.0.1", port=7861)
