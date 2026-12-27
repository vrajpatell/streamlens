"""Extension points. Nothing here is needed to use StreamLens; see docs/guides/plugins.md."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import metadata
from typing import Any, Protocol, runtime_checkable

from streamlens.errors import PluginError

logger = logging.getLogger("streamlens.plugins")

#: Incremented when a protocol below changes incompatibly.
PLUGIN_API_VERSION = 1
ENTRY_POINT_GROUP = "streamlens.plugins"


@runtime_checkable
class OutputRenderer(Protocol):
    """Draw an output for the dashboard: ``(input, output) -> image array``."""

    def __call__(self, input: Any, output: Any, /) -> Any: ...


@runtime_checkable
class ModelAdapter(Protocol):
    """Turn objects StreamLens does not understand into callables."""

    def supports(self, model: Any, /) -> bool: ...

    def adapt(self, model: Any, /) -> Callable[[Any], Any]: ...


@runtime_checkable
class Metric(Protocol):
    """A user-defined running metric. A fresh instance is created per session."""

    def update(self, input: Any, output: Any, label: Any, /) -> None: ...

    def value(self) -> float | None: ...


@runtime_checkable
class BlobBackend(Protocol):
    """Stores payload bytes by content hash. Metadata always stays in SQLite."""

    def write(self, sha256: str, data: bytes, /) -> None: ...

    def read(self, sha256: str, /) -> bytes: ...

    def delete(self, sha256: str, /) -> None: ...


@dataclass(frozen=True)
class Plugin:
    """A named bundle of extensions. Every field except ``name`` is optional."""

    name: str
    version: str = "0"
    api_version: int = PLUGIN_API_VERSION
    description: str = ""
    inputs: Mapping[str, Callable[..., Any]] = field(default_factory=dict)
    renderers: Mapping[str, OutputRenderer] = field(default_factory=dict)
    model_adapters: Sequence[ModelAdapter] = ()
    metrics: Mapping[str, Callable[[], Metric]] = field(default_factory=dict)
    trackers: Mapping[str, Callable[..., Any]] = field(default_factory=dict)
    comparators: Mapping[str, Callable[[Any, Any], Any]] = field(default_factory=dict)
    stages: Mapping[str, Callable[[Any], Any]] = field(default_factory=dict)
    blob_backends: Mapping[str, Callable[..., BlobBackend]] = field(default_factory=dict)


_CATEGORIES = (
    "inputs", "renderers", "metrics", "trackers", "comparators", "stages", "blob_backends",
)  # fmt: skip


class PluginRegistry:
    """Plugins enabled on one application. Installing a package never enables it by itself."""

    def __init__(self) -> None:
        self.plugins: dict[str, Plugin] = {}

    def enable(self, plugin: Plugin | str) -> Plugin:
        """Enable a plugin object, or load the installed entry point with this name."""
        loaded = _load(plugin) if isinstance(plugin, str) else plugin
        if not isinstance(loaded, Plugin):
            raise PluginError(
                f"{loaded!r} is not a streamlens.plugins.Plugin.",
                hint="The entry point must refer to a Plugin or to a function returning one.",
            )
        if loaded.api_version != PLUGIN_API_VERSION:
            raise PluginError(
                f"Plugin '{loaded.name}' uses plugin API {loaded.api_version}; this version of "
                f"StreamLens provides {PLUGIN_API_VERSION}.",
                hint="Install a compatible release of the plugin.",
            )
        existing = self.plugins.get(loaded.name)
        if existing is loaded:
            return loaded
        if existing is not None:
            raise PluginError(f"A plugin named '{loaded.name}' is already enabled.")
        for category in _CATEGORIES:
            for key in getattr(loaded, category):
                owner = self._owner(category, key)
                if owner is not None:
                    raise PluginError(
                        f"Plugins '{owner}' and '{loaded.name}' both define the "
                        f"{category[:-1].replace('_', ' ')} '{key}'."
                    )
        self.plugins[loaded.name] = loaded
        return loaded

    def _owner(self, category: str, key: str) -> str | None:
        return next((p.name for p in self.plugins.values() if key in getattr(p, category)), None)

    def names(self, category: str) -> list[str]:
        return sorted(key for p in self.plugins.values() for key in getattr(p, category))

    def lookup(self, category: str, key: str) -> Any:
        for plugin in self.plugins.values():
            entries = getattr(plugin, category)
            if key in entries:
                return entries[key]
        available = ", ".join(self.names(category)) or "none"
        raise PluginError(
            f"No enabled plugin provides the {category[:-1].replace('_', ' ')} '{key}'.",
            hint=f"Enable it with app.use(plugin). Currently available: {available}.",
        )

    def adapt(self, model: Any) -> Any:
        """Apply the first model adapter that supports ``model``, else return it unchanged."""
        for plugin in self.plugins.values():
            for adapter in plugin.model_adapters:
                if adapter.supports(model):
                    return adapter.adapt(model)
        return model


def discover() -> list[dict[str, str]]:
    """Installed plugins, listed from package metadata without importing them."""
    return [
        {
            "name": entry.name,
            "target": entry.value,
            "package": entry.dist.name if entry.dist else "",
            "version": entry.dist.version if entry.dist else "",
        }
        for entry in metadata.entry_points(group=ENTRY_POINT_GROUP)
    ]


def _load(name: str) -> Any:
    matches = list(metadata.entry_points(group=ENTRY_POINT_GROUP, name=name))
    if not matches:
        installed = ", ".join(sorted(p["name"] for p in discover())) or "none"
        raise PluginError(f"Plugin '{name}' is not installed.", hint=f"Installed: {installed}.")
    if len(matches) > 1:
        raise PluginError(f"Several installed packages provide a plugin named '{name}'.")
    try:
        loaded = matches[0].load()
        return loaded() if callable(loaded) and not isinstance(loaded, Plugin) else loaded
    except Exception as exc:
        raise PluginError(f"Plugin '{name}' failed to load: {exc}") from exc
