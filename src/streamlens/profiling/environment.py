from __future__ import annotations

import functools
import os
import platform
import sys
from importlib import metadata
from typing import Any

from streamlens._version import __version__

_PACKAGES = (
    "numpy", "pydantic", "pillow", "av", "fastapi", "uvicorn", "torch", "torchvision",
    "transformers", "datasets", "huggingface-hub", "onnxruntime", "gradio", "fastrtc", "trackio",
)  # fmt: skip


def package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


@functools.cache
def _static() -> dict[str, Any]:
    memory_gb: float | None = None
    try:
        memory_gb = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (AttributeError, ValueError, OSError):
        pass
    return {
        "streamlens": __version__,
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu": _cpu_name(),
        "cpu_count": os.cpu_count(),
        "memory_gb": memory_gb,
        "packages": {name: v for name in _PACKAGES if (v := package_version(name)) is not None},
    }


def capture_environment() -> dict[str, Any]:
    """Versions and hardware relevant to reproducibility.

    Contains no hostnames, usernames, paths, or environment variable values other than the
    listed thread settings.
    """
    info = dict(_static())
    torch = sys.modules.get("torch")
    if torch is not None and hasattr(torch, "get_num_threads"):
        info["torch_threads"] = torch.get_num_threads()
    threads = {
        name: os.environ[name]
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        if name in os.environ
    }
    if threads:
        info["thread_settings"] = threads
    return info


def _cpu_name() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("model name"):
                    return line.partition(":")[2].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()
