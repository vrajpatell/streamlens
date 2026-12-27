"""Exception hierarchy.

Every error carries an optional ``hint`` with a concrete next step. The hint is part of
``str(error)`` so it shows up in tracebacks, logs, and CLI output alike.
"""

from __future__ import annotations


class StreamLensError(Exception):
    """Base class for all errors raised by StreamLens."""

    code = "streamlens_error"

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        self.message = message
        self.hint = hint
        super().__init__(f"{message}\n\nHow to fix it: {hint}" if hint else message)


class ConfigurationError(StreamLensError):
    """An option, stream definition, or configuration file is invalid."""

    code = "configuration_error"


class MissingDependencyError(StreamLensError, ImportError):
    """An optional dependency is required for the requested feature."""

    code = "missing_dependency"

    def __init__(self, package: str, extra: str, feature: str) -> None:
        self.package = package
        self.extra = extra
        super().__init__(
            f"{feature} requires the optional package '{package}'.",
            hint=f'pip install "streamlens-ml[{extra}]"',
        )


class PayloadError(StreamLensError):
    """A value could not be converted, encoded, or decoded."""

    code = "payload_error"


class PayloadTooLargeError(PayloadError):
    """A payload exceeds the configured size limit."""

    code = "payload_too_large"


class ProtocolError(StreamLensError):
    """A peer sent a message that violates the event protocol."""

    code = "protocol_error"


class SessionClosedError(StreamLensError):
    """An operation was attempted on a session that is no longer running."""

    code = "session_closed"


class CapacityError(StreamLensError):
    """A configured concurrency or resource limit was reached."""

    code = "capacity_exceeded"


class InferenceTimeoutError(StreamLensError):
    """A processor exceeded its configured time budget."""

    code = "inference_timeout"


class ProcessorCrashedError(StreamLensError):
    """The operating system ended a worker process, for example after a crash in native code."""

    code = "processor_crashed"


class ConsentRequiredError(StreamLensError):
    """Raw camera or microphone data would be stored without explicit consent."""

    code = "consent_required"


class SessionNotFoundError(StreamLensError, KeyError):
    """No stored session matches the given id or name."""

    code = "session_not_found"

    def __str__(self) -> str:  # KeyError would otherwise repr() the message
        return str(self.args[0])


class RecordingError(StreamLensError):
    """A session could not be recorded or its recording is unusable."""

    code = "recording_error"


class CorruptSessionError(RecordingError):
    """Stored data failed an integrity check."""

    code = "corrupt_session"


class BundleError(RecordingError):
    """A session bundle is malformed, unsafe, or uses an unsupported schema."""

    code = "bundle_error"


class PluginError(StreamLensError):
    """A plugin is missing, incompatible, or failed to load."""

    code = "plugin_error"
