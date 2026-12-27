"""Validated runtime and server configuration.

Precedence, lowest to highest: defaults, ``streamlens.toml``, ``STREAMLENS_*`` environment
variables, explicit arguments.
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from streamlens.errors import ConfigurationError

CONFIG_FILENAME = "streamlens.toml"


class Backpressure(StrEnum):
    """What a full queue does with a new item."""

    DROP_OLDEST = "drop_oldest"
    DROP_NEWEST = "drop_newest"
    BLOCK = "block"


class _Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, use_enum_values=False)

    @classmethod
    def build(cls, base: Self | None = None, **overrides: Any) -> Self:
        """Validate ``overrides`` on top of ``base`` and report problems readably."""
        data = base.model_dump() if base is not None else {}
        data.update({key: value for key, value in overrides.items() if value is not None})
        try:
            return cls.model_validate(data)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(map(str, err['loc'])) or 'value'}: {err['msg']}" for err in exc.errors()
            )
            raise ConfigurationError(
                f"Invalid {cls.__name__}: {problems}.",
                hint=f"Valid options are: {', '.join(sorted(cls.model_fields))}.",
            ) from exc


class RuntimeConfig(_Settings):
    """Limits and policies that apply to each stream session."""

    queue_size: int = Field(8, ge=1, le=100_000, description="Input queue capacity in items.")
    backpressure: Backpressure = Field(
        Backpressure.DROP_OLDEST, description="Policy when the input queue is full."
    )
    concurrency: int = Field(
        1, ge=1, le=256, description="Items of one session processed at once. Output stays ordered."
    )
    executor: Literal["thread", "process", "inline"] = Field(
        "thread", description="Where synchronous processors run."
    )
    timeout: float | None = Field(None, gt=0, description="Seconds allowed per item.")
    sample_every: int = Field(1, ge=1, description="Process every n-th input.")
    max_fps: float | None = Field(None, gt=0, description="Upper bound on accepted inputs/second.")
    metrics_window: int = Field(2048, ge=16, le=1_000_000, description="Samples kept per metric.")
    seed: int | None = Field(None, description="Seed applied to random and numpy before a run.")


class ServerConfig(_Settings):
    """Network-facing limits. Defaults are safe for a single developer on localhost."""

    host: str = Field("127.0.0.1", description="Interface to listen on.")
    port: int = Field(7860, ge=0, le=65535, description="0 picks a free port.")
    allow_public: bool = Field(False, description="Permit binding to a non-loopback interface.")
    auth_token: str | None = Field(None, description="Token required on every request when set.")
    public_without_auth: bool = Field(
        False, description="Do not generate a token for public servers. Use with read_only."
    )
    allowed_origins: tuple[str, ...] = Field((), description="Extra browser origins to accept.")
    allowed_hosts: tuple[str, ...] = Field((), description="Extra Host header values to accept.")
    read_only: bool = Field(
        False, description="Disable recording, replay, import, annotation, and deletion over HTTP."
    )
    max_sessions: int = Field(8, ge=1, le=10_000, description="Live sessions at once.")
    max_payload_bytes: int = Field(8 * 1024 * 1024, ge=1024, description="Size of one input.")
    max_import_bytes: int = Field(
        1024 * 1024 * 1024, ge=1024, description="Size of an uploaded bundle."
    )
    max_image_pixels: int = Field(3840 * 2160, ge=1, description="Pixels of one image.")
    outbox_size: int = Field(64, ge=2, description="Undelivered events kept per client.")
    heartbeat_interval: float = Field(5.0, gt=0, description="Seconds between heartbeats.")
    idle_timeout: float = Field(30.0, gt=0, description="Close clients silent for this long.")
    reconnect_grace: float = Field(10.0, ge=0, description="Seconds a session survives its socket.")
    metrics_interval: float = Field(0.5, gt=0, description="Seconds between metrics events.")
    demo_mode: bool = Field(False, description="Label the dashboard as a demo with sample data.")


def home_dir() -> Path:
    """Directory holding recorded sessions (``STREAMLENS_HOME``, default ``~/.streamlens``)."""
    return Path(os.environ.get("STREAMLENS_HOME") or Path.home() / ".streamlens").expanduser()


def load_file(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Read ``[runtime]`` and ``[server]`` tables from a TOML file.

    With no ``path`` the file ``streamlens.toml`` in the working directory is used if present.
    """
    candidate = Path(path) if path is not None else Path(CONFIG_FILENAME)
    if not candidate.is_file():
        if path is not None:
            raise ConfigurationError(f"Configuration file not found: {candidate}")
        return {}
    try:
        data = tomllib.loads(candidate.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise ConfigurationError(f"{candidate} is not valid TOML: {exc}") from exc
    unknown = set(data) - {"runtime", "server"}
    if unknown:
        raise ConfigurationError(
            f"{candidate} has unknown tables: {', '.join(sorted(unknown))}.",
            hint="Use the [runtime] and [server] tables.",
        )
    return data


def from_env(section: Literal["runtime", "server"]) -> dict[str, Any]:
    """Collect ``STREAMLENS_<FIELD>`` variables for the given section."""
    model: type[_Settings] = RuntimeConfig if section == "runtime" else ServerConfig
    values: dict[str, Any] = {}
    for name in model.model_fields:
        raw = os.environ.get(f"STREAMLENS_{name.upper()}")
        if raw is None or raw == "":
            continue
        values[name] = (
            tuple(part.strip() for part in raw.split(",") if part.strip())
            if name in ("allowed_origins", "allowed_hosts")
            else raw
        )
    return values


def resolve_runtime(
    file: Mapping[str, Any] | None = None, base: RuntimeConfig | None = None, **overrides: Any
) -> RuntimeConfig:
    merged = {**(file or {}), **from_env("runtime"), **_present(overrides)}
    return RuntimeConfig.build(base, **merged)


def resolve_server(file: Mapping[str, Any] | None = None, **overrides: Any) -> ServerConfig:
    merged = {**(file or {}), **from_env("server"), **_present(overrides)}
    return ServerConfig.build(None, **merged)


def _present(values: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in values.items() if value is not None}
