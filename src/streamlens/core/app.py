"""Applications: a registry of streams plus the resources they share."""

from __future__ import annotations

import contextvars
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, TypeVar, get_args

from streamlens.config import RuntimeConfig, resolve_runtime, resolve_server
from streamlens.core.processor import (
    AppScope,
    Stage,
    StreamDefinition,
    target_name,
    validate_target,
)
from streamlens.core.types import InputKind, OutputKind
from streamlens.errors import ConfigurationError
from streamlens.runtime.engine import EventSink, Executors, StreamSession

if TYPE_CHECKING:
    from pathlib import Path

    from fastapi import FastAPI

    from streamlens.plugins import Plugin
    from streamlens.recording import Store

F = TypeVar("F", bound=Callable[..., Any])

INPUT_KINDS: tuple[str, ...] = get_args(InputKind)
OUTPUT_KINDS: tuple[str, ...] = get_args(OutputKind)


class App:
    """A set of streams that are configured, launched, and closed together."""

    def __init__(
        self,
        name: str = "StreamLens",
        *,
        config: RuntimeConfig | None = None,
        store: Store | str | Path | None = None,
        plugins: Iterable[Plugin | str] = (),
        **options: Any,
    ) -> None:
        self.name = name
        self.config = resolve_runtime(base=config, **options)
        self.streams: dict[str, StreamDefinition] = {}
        self._store = store
        self._executors: Executors | None = None
        self._scope = AppScope()
        from streamlens.plugins import PluginRegistry

        self.plugins = PluginRegistry()
        for plugin in plugins:
            self.use(plugin)

    def __repr__(self) -> str:
        return f"App(name={self.name!r}, streams={list(self.streams)})"

    # -- registration --------------------------------------------------------------------

    def stream(
        self,
        target: Any = None,
        /,
        *,
        input: InputKind = "json",
        output: OutputKind = "json",
        name: str | None = None,
        preprocess: Stage | str | Iterable[Stage | str] = (),
        postprocess: Stage | str | Iterable[Stage | str] = (),
        render: Callable[[Any, Any], Any] | str | None = None,
        metrics: Iterable[str] = (),
        description: str | None = None,
        revision: str | None = None,
        **options: Any,
    ) -> Any:
        """Register a processor. Usable as a decorator or as ``app.stream(obj, input=...)``.

        The function is returned unchanged, so it stays callable and testable on its own.
        ``render(input, output)`` draws a preview image for the dashboard. Strings in
        ``preprocess``, ``postprocess``, ``render``, and ``metrics`` name plugin extensions.
        Extra keyword arguments override :class:`~streamlens.RuntimeConfig` for this stream.
        """

        decorating = target is None

        def register(processor: Any) -> Any:
            stream_name = name or target_name(processor)
            self._register(
                StreamDefinition(
                    name=stream_name,
                    target=self.plugins.adapt(processor),
                    input=input,
                    output=output,
                    preprocess=self._resolve_stages(preprocess),
                    postprocess=self._resolve_stages(postprocess),
                    render=self.plugins.lookup("renderers", render)
                    if isinstance(render, str)
                    else render,
                    metrics=tuple(metrics),
                    description=_describe(processor) if description is None else description,
                    revision=revision,
                    options=options,
                )
            )
            if decorating:
                # Only a decorator belongs to the function's own definition. Registering an
                # existing function with app.stream(fn, ...) must not affect other apps.
                _declare(processor, self.streams[stream_name])
            return processor

        return register if decorating else register(target)

    def _resolve_stages(self, value: Any) -> tuple[Stage, ...]:
        items = [value] if isinstance(value, str) or callable(value) else list(value)
        return _stages(
            self.plugins.lookup("stages", item) if isinstance(item, str) else item for item in items
        )

    def _register(self, definition: StreamDefinition) -> None:
        name = definition.name
        if not name or len(name) > 100 or any(c in name for c in "/\\?#\x00"):
            raise ConfigurationError(
                f"Invalid stream name {name!r}.",
                hint="Use 1-100 characters without slashes, '?' or '#'.",
            )
        if name in self.streams:
            raise ConfigurationError(
                f"A stream named '{name}' already exists in {self.name!r}.",
                hint='Pass a unique name: @app.stream(name="other-name", ...).',
            )
        _check_kind("input", definition.input, INPUT_KINDS)
        _check_kind("output", definition.output, OUTPUT_KINDS)
        validate_target(definition.target, name)
        for metric in definition.metrics:
            self.plugins.lookup("metrics", metric)
        RuntimeConfig.build(self.config, **definition.options)  # validates option names early
        self.streams[name] = definition

    def use(self, plugin: Plugin | str) -> None:
        """Enable a plugin by instance or by installed entry point name."""
        self.plugins.enable(plugin)

    def get(self, stream: str | Callable[..., Any] | None = None) -> StreamDefinition:
        if stream is None:
            if len(self.streams) == 1:
                return next(iter(self.streams.values()))
            raise ConfigurationError(
                f"{self.name!r} has {len(self.streams)} streams; name the one to use.",
                hint=f"Available: {', '.join(self.streams) or 'none - register one first'}.",
            )
        if isinstance(stream, str):
            if stream in self.streams:
                return self.streams[stream]
            raise ConfigurationError(
                f"There is no stream named '{stream}'.",
                hint=f"Available: {', '.join(self.streams) or 'none - register one first'}.",
            )
        for definition in self.streams.values():
            if definition.target is stream:
                return definition
        raise ConfigurationError(f"{target_name(stream)} is not registered on {self.name!r}.")

    # -- execution -----------------------------------------------------------------------

    @property
    def executors(self) -> Executors:
        if self._executors is None:
            self._executors = Executors()
        return self._executors

    @property
    def store(self) -> Store:
        """The session store, created on first use."""
        from streamlens.recording import Store

        if not isinstance(self._store, Store):
            self._store = Store(self._store)
        return self._store

    def runtime_config(self, stream: StreamDefinition, **overrides: Any) -> RuntimeConfig:
        return RuntimeConfig.build(self.config, **{**stream.options, **overrides})

    def open_session(
        self,
        stream: str | Callable[..., Any] | StreamDefinition | None = None,
        *,
        sinks: Iterable[EventSink] = (),
        session_id: str | None = None,
        **overrides: Any,
    ) -> StreamSession:
        """Create an unstarted session for programmatic use::

        async with app.open_session("detect") as session:
            await session.submit(frame)
            await session.drain()
        """
        definition = stream if isinstance(stream, StreamDefinition) else self.get(stream)
        return StreamSession(
            definition,
            config=self.runtime_config(definition, **overrides),
            sinks=sinks,
            executors=self.executors,
            app_scope=self._scope,
            session_id=session_id,
        )

    def asgi(self, **server_options: Any) -> FastAPI:
        """Return a FastAPI application, for mounting or custom deployment."""
        from streamlens.server import create_app

        return create_app(self, resolve_server(None, **server_options))

    def launch(
        self,
        *,
        tracking: Any = None,
        open_browser: bool | None = None,
        block: bool = True,
        **server_options: Any,
    ) -> Any:
        """Serve the dashboard and streaming API. Binds to localhost unless told otherwise.

        With ``block=False`` the server runs in the background and a handle with ``url`` and
        ``close()`` is returned.
        """
        from streamlens.server import launch

        return launch(
            self,
            resolve_server(None, **server_options),
            tracking=tracking,
            open_browser=open_browser,
            block=block,
        )

    def close(self) -> None:
        """Release worker pools and application-scoped dependencies."""
        try:
            self._scope.close()
        finally:
            if self._executors is not None:
                self._executors.shutdown(wait=False)
                self._executors = None

    def __enter__(self) -> App:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _stages(value: Stage | Iterable[Stage]) -> tuple[Stage, ...]:
    if callable(value):
        return (value,)
    stages = tuple(value)
    for stage in stages:
        if not callable(stage):
            raise ConfigurationError(
                f"Pipeline stage {stage!r} is not callable.",
                hint="Pass functions that take one value and return the transformed value.",
            )
    return stages


def _describe(processor: Any) -> str:
    if not (hasattr(processor, "__name__") or "__doc__" in vars(type(processor))):
        return ""
    return (getattr(processor, "__doc__", None) or "").strip().partition("\n")[0]


def _check_kind(side: str, value: str, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        raise ConfigurationError(
            f"Unknown {side} kind '{value}'.", hint=f"Use one of: {', '.join(allowed)}."
        )


def _declare(target: Any, definition: StreamDefinition) -> None:
    """Remember the declaration on the function so session.run(fn) knows its kinds."""
    try:
        target.__streamlens__ = definition
    except (AttributeError, TypeError):
        pass  # bound methods and slotted objects cannot carry attributes


def definition_of(
    target: Any,
    *,
    input: str | None = None,
    output: str | None = None,
    default_input: str = "json",
    name: str | None = None,
    preprocess: Stage | Iterable[Stage] | None = None,
) -> StreamDefinition:
    """Build a definition for any callable, reusing its ``@stream`` declaration if present."""
    if isinstance(target, StreamDefinition):
        base = target
    else:
        declared = getattr(target, "__streamlens__", None)
        # A subclass or copied function may carry a stale attribute; check identity.
        if isinstance(declared, StreamDefinition) and declared.target is target:
            base = declared
        else:
            adapted = current_app().plugins.adapt(target)
            validate_target(adapted, target_name(target))
            base = StreamDefinition(
                name=target_name(target),
                target=adapted,
                input=default_input,  # type: ignore[arg-type]
                output=_guess_output(target),
            )
    changes: Mapping[str, Any] = {
        key: value
        for key, value in {
            "input": input,
            "output": output,
            "name": name,
            "preprocess": None if preprocess is None else _stages(preprocess),
        }.items()
        if value is not None
    }
    if not changes:
        return base
    import dataclasses

    return dataclasses.replace(base, **changes)


def _guess_output(target: Any) -> OutputKind:
    task = getattr(target, "task", None)
    if task in ("image-classification", "object-detection", "audio-classification"):
        return "predictions"
    return "json"


# -- module-level convenience ------------------------------------------------------------

_current: contextvars.ContextVar[App | None] = contextvars.ContextVar(
    "streamlens_app", default=None
)
_default: App | None = None


def current_app() -> App:
    """The application used by ``streamlens.stream`` and ``streamlens.launch``.

    Inside ``use_app`` it is that application; otherwise a process-wide default.
    """
    global _default
    scoped = _current.get()
    if scoped is not None:
        return scoped
    if _default is None:
        _default = App()
    return _default


@contextmanager
def use_app(app: App) -> Iterator[App]:
    """Route module-level calls to ``app`` within the block, isolated per task and thread."""
    token = _current.set(app)
    try:
        yield app
    finally:
        _current.reset(token)


def reset() -> None:
    """Close and forget the default application. Useful between tests and in notebooks."""
    global _default
    if _default is not None:
        _default.close()
        _default = None
