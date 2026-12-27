"""Input sources."""

from streamlens.inputs.base import InputSource, resolve_source, supports_source
from streamlens.inputs.files import AudioFile, VideoFile
from streamlens.inputs.iterables import IterableSource
from streamlens.inputs.synthetic import SyntheticAudio, SyntheticFrames, SyntheticText

__all__ = [
    "AudioFile",
    "InputSource",
    "IterableSource",
    "SyntheticAudio",
    "SyntheticFrames",
    "SyntheticText",
    "VideoFile",
    "resolve_source",
    "supports_source",
]
