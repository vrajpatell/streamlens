from __future__ import annotations

import subprocess
import sys
import threading

import numpy as np
import pytest

import streamlens as sl
from streamlens.errors import ConfigurationError


def test_public_names_match_lazy_exports() -> None:
    assert set(sl.__all__) == {"__version__", *sl._EXPORTS}
    for name in sl.__all__:
        assert getattr(sl, name) is not None
    with pytest.raises(AttributeError, match="nope"):
        _ = sl.nope


def test_import_is_light() -> None:
    code = (
        "import sys, streamlens as sl\n"
        "sl.App; sl.record; sl.compare; sl.benchmark; sl.stream\n"
        "heavy = {'torch','transformers','gradio','fastrtc','trackio','fastapi','uvicorn',"
        "'onnxruntime','datasets','mcp','PIL','av','psutil'}\n"
        "print(sorted(heavy & set(sys.modules)))"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.stdout.strip() == "[]", result.stderr


def test_decorator_returns_the_function_unchanged() -> None:
    app = sl.App()

    @app.stream(input="webcam", output="image", queue_size=3)
    def process(frame: np.ndarray) -> np.ndarray:
        """Flip the frame.

        Details."""
        return frame[:, ::-1]

    frame = np.arange(12).reshape(2, 2, 3)
    np.testing.assert_array_equal(process(frame), frame[:, ::-1])
    definition = app.get("process")
    assert definition is app.get(process) is app.get()
    assert (definition.input, definition.output) == ("webcam", "image")
    assert definition.description == "Flip the frame."
    assert app.runtime_config(definition).queue_size == 3


def test_module_level_calls_follow_use_app() -> None:
    first, second = sl.App("first"), sl.App("second")
    with sl.use_app(first):
        sl.stream(len, name="a")
        with sl.use_app(second):
            sl.stream(len, name="b")
        assert sl.current_app() is first
    assert (list(first.streams), list(second.streams)) == (["a"], ["b"])
    assert not sl.current_app().streams


def test_use_app_does_not_leak_into_other_threads() -> None:
    seen: list[sl.App] = []
    app = sl.App()
    with sl.use_app(app):
        thread = threading.Thread(target=lambda: seen.append(sl.current_app()))
        thread.start()
        thread.join()
    assert seen[0] is not app


@pytest.mark.parametrize(
    ("register", "message"),
    [
        (lambda app: app.stream(lambda f: f, input="camera", name="x"), "Unknown input kind"),
        (lambda app: app.stream(lambda f: f, output="jpg", name="x"), "Unknown output kind"),
        (lambda app: app.stream(lambda f: f, name="x", queue_sizes=1), "queue_sizes"),
        (lambda app: app.stream(lambda f: f, name="x", queue_size=0), "queue_size"),
        (lambda app: app.stream(lambda: 1, name="x"), "accepts no arguments"),
        (lambda app: app.stream(lambda a, b: a, name="x"), "requires 2 arguments"),
        (lambda app: app.stream(3, name="x"), "not usable"),
        (lambda app: app.stream(type("Empty", (), {})), "cannot process"),
        (lambda app: app.stream(len, name="a/b"), "Invalid stream name"),
        (lambda app: app.stream(len, name="x", preprocess=[1]), "not callable"),
        (lambda app: (app.stream(len, name="x"), app.stream(len, name="x")), "already exists"),
        (lambda app: app.get("missing"), "no stream named"),
        (lambda app: app.get(), "0 streams"),
        (lambda app: app.get(len), "not registered"),
    ],
)
def test_mistakes_fail_early_with_a_remedy(register: object, message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        register(sl.App())  # type: ignore[operator]


def test_runtime_configuration_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STREAMLENS_QUEUE_SIZE", "5")
    app = sl.App(concurrency=2)
    app.stream(len, name="own", queue_size=9)
    app.stream(max, name="inherited")
    assert app.runtime_config(app.get("inherited")).queue_size == 5
    assert app.runtime_config(app.get("own")).queue_size == 9
    assert app.runtime_config(app.get("own"), queue_size=1).queue_size == 1
    assert app.config.concurrency == 2


def test_repr_and_context_manager() -> None:
    with sl.App("demo") as app:
        app.stream(len, name="length")
        assert repr(app) == "App(name='demo', streams=['length'])"
