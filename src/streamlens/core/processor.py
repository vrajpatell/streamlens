"""Normalize user callables into one execution contract.

Functions, async functions, generators, async generators, callable objects, and stateful
processor classes all end up as a `BoundProcessor`: something with a known execution
style that belongs to exactly one session.
"""

from __future__ import annotations

import hashlib
import inspect
import threading
import typing
from collections.abc import Callable, Generator, Iterable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, runtime_checkable

from streamlens.core.context import Context, Dependency
from streamlens.core.types import (
    PAYLOAD_OF_INPUT,
    Conversion,
    InputKind,
    OutputKind,
    conversion_for,
)
from streamlens.errors import ConfigurationError

Stage = Callable[[Any], Any]


class Style(Enum):
    SYNC = "sync"
    ASYNC = "async"
    GENERATOR = "generator"
    ASYNC_GENERATOR = "async_generator"


@runtime_checkable
class Processor(Protocol):
    """A stateful processor. ``setup`` and ``teardown`` are optional hooks."""

    def process(self, value: Any, /) -> Any: ...


def call_style(target: Any) -> Style:
    fn = target if inspect.isroutine(target) else getattr(target, "__call__", target)  # noqa: B004
    if inspect.isasyncgenfunction(fn):
        return Style.ASYNC_GENERATOR
    if inspect.iscoroutinefunction(fn):
        return Style.ASYNC
    if inspect.isgeneratorfunction(fn):
        return Style.GENERATOR
    return Style.SYNC


@dataclass(frozen=True)
class StreamDefinition:
    """Immutable description of a registered stream."""

    name: str
    target: Any
    input: InputKind = "json"
    output: OutputKind = "json"
    preprocess: tuple[Stage, ...] = ()
    postprocess: tuple[Stage, ...] = ()
    render: Callable[[Any, Any], Any] | None = None
    metrics: tuple[str, ...] = ()
    description: str = ""
    revision: str | None = None
    options: dict[str, Any] = field(default_factory=dict)

    @property
    def payload_kind(self) -> str:
        return PAYLOAD_OF_INPUT[self.input]


class _DependencyStore:
    """Caches dependency values and runs their teardown in reverse order."""

    def __init__(self) -> None:
        self._values: dict[int, Any] = {}
        self._generators: list[Generator[Any, None, None]] = []
        self._lock = threading.RLock()  # application scope is shared by concurrent sessions

    def get(self, dep: Dependency[Any]) -> Any:
        key = id(dep)
        with self._lock:
            if key not in self._values:
                if inspect.isgeneratorfunction(dep.factory):
                    generator = dep.factory()
                    self._values[key] = next(generator)
                    self._generators.append(generator)
                else:
                    self._values[key] = dep.factory()
            return self._values[key]

    def close(self) -> None:
        errors: list[Exception] = []
        while self._generators:
            try:
                next(self._generators.pop(), None)
            except Exception as exc:
                errors.append(exc)
        self._values.clear()
        if errors:
            raise errors[0]


AppScope = _DependencyStore


class BoundProcessor:
    """A callable resolved for one session: dependencies injected, input conversion chosen."""

    def __init__(self, definition: StreamDefinition, app_scope: AppScope | None = None) -> None:
        self.definition = definition
        self._session_scope = _DependencyStore()
        self._app_scope = app_scope or self._session_scope
        self._instance: Any = None
        self._call: Callable[..., Any] = _missing
        self._kwargs: dict[str, Any] = {}
        self._context_name: str | None = None
        self.conversion = Conversion.NONE
        self.style = Style.SYNC

    def open(self) -> None:
        """Instantiate, inject dependencies, and run ``setup``. May block; call in a thread."""
        target = self.definition.target
        if inspect.isclass(target):
            try:
                target = target()
            except TypeError as exc:
                raise ConfigurationError(
                    f"Could not create {self.definition.target.__name__}(): {exc}",
                    hint="Stateful processors are created once per session without arguments. "
                    "Pass a configured instance instead if it is safe to share.",
                ) from exc
            self._instance = target
        elif not inspect.isroutine(target) and (
            hasattr(target, "setup") or hasattr(target, "teardown")
        ):
            self._instance = target
        setup = getattr(self._instance, "setup", None)
        if callable(setup):
            setup()
        if _is_pipeline(target):
            from streamlens.integrations.transformers import PipelineAdapter

            target = PipelineAdapter(target)
        self._call = resolve_callable(target)
        self.style = call_style(self._call)
        self._inspect_parameters()

    def _inspect_parameters(self) -> None:
        parameters, hints = _signature(self._call)
        first = True
        for name, parameter in parameters.items():
            annotation = hints.get(name, parameter.annotation)
            if _is_context(annotation):
                self._context_name = name
            elif isinstance(parameter.default, Dependency):
                scope = self._app_scope if parameter.default.scope == "app" else self._session_scope
                self._kwargs[name] = scope.get(parameter.default)
            elif first:
                first = False
                given = None if annotation is inspect.Parameter.empty else annotation
                self.conversion = conversion_for(given, self.definition.payload_kind)

    @property
    def needs_context(self) -> bool:
        return self._context_name is not None

    @property
    def has_dependencies(self) -> bool:
        return bool(self._kwargs)

    def invoke(self, value: Any, context: Context) -> Any:
        if self._context_name is None and not self._kwargs:
            return self._call(value)
        kwargs = dict(self._kwargs)
        if self._context_name is not None:
            kwargs[self._context_name] = context
        return self._call(value, **kwargs)

    def close(self) -> None:
        try:
            teardown = getattr(self._instance, "teardown", None)
            if callable(teardown):
                teardown()
        finally:
            self._instance = None
            self._session_scope.close()


def _is_context(annotation: Any) -> bool:
    """Whether a parameter wants the context; ``Context | None`` also works without a stream."""
    return (
        annotation is Context
        or (isinstance(annotation, str) and annotation in ("Context", "sl.Context"))
        or Context in typing.get_args(annotation)
    )


def _missing(*_: Any) -> Any:
    raise RuntimeError("BoundProcessor.open() was not called")


def _signature(call: Any) -> tuple[dict[str, inspect.Parameter], dict[str, Any]]:
    try:
        parameters = dict(inspect.signature(call).parameters)
    except (TypeError, ValueError):
        return {}, {}
    fn = call if inspect.isroutine(call) else getattr(type(call), "__call__", call)  # noqa: B004
    try:
        hints = typing.get_type_hints(fn)
    except Exception:  # unresolvable forward references: fall back to raw annotations
        hints = {}
    return parameters, hints


def resolve_callable(target: Any) -> Callable[..., Any]:
    process = getattr(target, "process", None)
    if not inspect.isroutine(target) and callable(process) and not _is_pipeline(target):
        return typing.cast(Callable[..., Any], process)
    if callable(target):
        return typing.cast(Callable[..., Any], target)
    raise ConfigurationError(
        f"{type(target).__name__} object is not usable as a processor.",
        hint="Pass a function, a callable object, or an object with a process(value) method.",
    )


def _is_pipeline(target: Any) -> bool:
    """True for ``transformers.Pipeline`` instances, detected without importing transformers."""
    return any(
        cls.__module__.startswith("transformers.pipelines") and cls.__name__ == "Pipeline"
        for cls in type(target).__mro__
    )


def validate_target(target: Any, name: str) -> None:
    """Fail at registration time for processors that can never be called correctly."""
    if inspect.isclass(target):
        if not (hasattr(target, "process") or "__call__" in vars(target)):
            raise ConfigurationError(
                f"Class {target.__name__} cannot process stream items.",
                hint="Define a process(self, value) method.",
            )
        return
    call = resolve_callable(target)
    parameters, hints = _signature(call)
    if not parameters:
        try:
            inspect.signature(call)
        except (TypeError, ValueError):
            return  # builtins without introspection
        raise ConfigurationError(
            f"Processor '{name}' accepts no arguments.",
            hint=f"Accept the stream item, for example: def {name}(frame): ...",
        )
    required = [
        p.name
        for p in parameters.values()
        if p.default is inspect.Parameter.empty
        and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        and not _is_context(hints.get(p.name, p.annotation))
    ]
    if len(required) > 1:
        raise ConfigurationError(
            f"Processor '{name}' requires {len(required)} arguments ({', '.join(required)}) but "
            "receives one stream item.",
            hint="Provide extra values with streamlens.Depends(...) or default arguments, and "
            "annotate a parameter with streamlens.Context for metadata.",
        )


def describe_target(target: Any, revision: str | None = None) -> dict[str, Any]:
    """Identify a model for provenance.

    A pinned Hub commit is preferred. Otherwise the source code hash distinguishes edits to a
    plain function; it does not cover closures, weights, or helpers the function calls.
    """
    explicit = getattr(target, "__streamlens_model__", None)
    if isinstance(explicit, dict):
        return {**explicit, **({"revision": revision} if revision else {})}
    info: dict[str, Any] = {"name": target_name(target), "type": _qualified_name(target)}
    if _is_pipeline(target):
        from streamlens.integrations.transformers import describe_pipeline

        info = describe_pipeline(target)
    else:
        source = _source_hash(target)
        if source:
            info["source_hash"] = source
    if revision:
        info["revision"] = revision
    return info


def target_name(target: Any) -> str:
    name = getattr(target, "__name__", None)
    if isinstance(name, str) and name != "<lambda>":
        return name
    return "lambda" if name else type(target).__name__


def _qualified_name(target: Any) -> str:
    cls_or_fn = target if hasattr(target, "__qualname__") else type(target)
    # Built-in methods such as str.upper have no __module__.
    return f"{getattr(cls_or_fn, '__module__', None) or 'builtins'}.{cls_or_fn.__qualname__}"


def _source_hash(target: Any) -> str | None:
    subject = target if inspect.isroutine(target) or inspect.isclass(target) else type(target)
    try:
        source = inspect.getsource(subject)
    except (OSError, TypeError):
        return None
    return hashlib.sha256(source.encode()).hexdigest()[:12]


def describe_stages(stages: Iterable[Stage]) -> list[dict[str, Any]]:
    described = []
    for stage in stages:
        info = describe_target(stage)
        params = getattr(stage, "params", None)
        if isinstance(params, dict):
            info["params"] = params
        described.append(info)
    return described
