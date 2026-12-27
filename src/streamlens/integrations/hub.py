"""Hugging Face Hub: find, inspect, and pin models (``streamlens-ml[huggingface]``).

Authentication is left to ``huggingface_hub`` (``hf auth login`` or ``HF_TOKEN``). StreamLens
never stores, prints, or records a token.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from streamlens.errors import ConfigurationError
from streamlens.utils import require

COMMIT_HASH = re.compile(r"[0-9a-f]{40}")
_WHOLE_FILE = 16 * 1024 * 1024
_EDGE = 1024 * 1024


class ModelSummary(BaseModel):
    """What to know about a Hub model before using it."""

    id: str
    #: Commit the information refers to. Pin it as ``revision`` for reproducible runs.
    commit: str | None = None
    task: str | None = None
    library: str | None = None
    license: str | None = None
    downloads: int | None = None
    gated: bool = False
    size_bytes: int | None = None
    #: False when weights exist only in pickle-based formats.
    safetensors: bool | None = None
    #: The repository contains Python files; the model may need ``allow_remote_code``.
    custom_code: bool | None = None


class ResolvedModel(BaseModel):
    id: str
    commit: str
    path: str


def _hub() -> Any:
    return require("huggingface_hub", extra="huggingface", feature="Hugging Face Hub access")


@contextmanager
def translate_errors(repo_id: str, revision: str | None = None) -> Iterator[None]:
    """Turn the Hub's exceptions into short, actionable errors."""
    errors = require("huggingface_hub.errors", extra="huggingface", feature="Hugging Face Hub")
    target = f"{repo_id}@{revision}" if revision else repo_id
    try:
        yield
    except errors.GatedRepoError as exc:
        raise ConfigurationError(
            f"{repo_id} is gated.",
            hint="Accept its terms on the model page and sign in with `hf auth login`.",
        ) from exc
    except errors.RevisionNotFoundError as exc:
        raise ConfigurationError(f"{repo_id} has no revision '{revision}'.") from exc
    except errors.RepositoryNotFoundError as exc:
        raise ConfigurationError(
            f"{repo_id} was not found on the Hub.",
            hint="Check the name. Private repositories need `hf auth login`.",
        ) from exc
    except (errors.LocalEntryNotFoundError, errors.OfflineModeIsEnabled) as exc:
        raise ConfigurationError(
            f"{target} is not in the local cache and the Hub could not be used.",
            hint=f"Download it once while online: `hf download {repo_id}`.",
        ) from exc


def _summary(info: Any) -> ModelSummary:
    tags = info.tags or []
    files = info.siblings
    names = [f.rfilename for f in files] if files else None
    sizes = [f.size for f in files or [] if f.size is not None]
    return ModelSummary(
        id=info.id,
        commit=info.sha,
        task=info.pipeline_tag,
        library=info.library_name,
        license=next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), None),
        downloads=info.downloads,
        gated=bool(info.gated),
        size_bytes=sum(sizes) if sizes else None,
        safetensors=any(n.endswith(".safetensors") for n in names) if names else None,
        custom_code=any(n.endswith(".py") for n in names) if names else "custom_code" in tags,
    )


def find_models(
    task: str | None = None,
    search: str | None = None,
    *,
    library: str | None = "transformers",
    sort: str = "downloads",
    limit: int = 10,
    endpoint: str | None = None,
) -> list[ModelSummary]:
    """Search the Hub, for example ``find_models("image-classification", limit=5)``."""
    models = (
        _hub()
        .HfApi(endpoint=endpoint)
        .list_models(pipeline_tag=task, search=search, filter=library, sort=sort, limit=limit)
    )
    return [_summary(model) for model in models]


def describe_model(
    repo_id: str, *, revision: str | None = None, endpoint: str | None = None
) -> ModelSummary:
    """License, size, weight format, and exact commit of one model."""
    with translate_errors(repo_id, revision):
        info = (
            _hub()
            .HfApi(endpoint=endpoint)
            .model_info(repo_id, revision=revision, files_metadata=True)
        )
    return _summary(info)


def resolve_model(
    repo_id: str,
    *,
    revision: str | None = None,
    offline: bool = False,
    cache_dir: str | Path | None = None,
) -> ResolvedModel:
    """Download a model snapshot, or find it in the cache with ``offline=True``.

    Pickle-based weights are skipped. The result names the exact commit.
    """
    with translate_errors(repo_id, revision):
        path = _hub().snapshot_download(
            repo_id,
            revision=revision,
            local_files_only=offline,
            cache_dir=cache_dir,
            ignore_patterns=["*.bin", "*.pt", "*.pth", "*.ckpt", "*.h5", "*.msgpack", "*.pkl"],
        )
    return ResolvedModel(id=repo_id, commit=Path(path).name, path=path)


def resolve_commit(
    repo_id: str, *, revision: str | None = None, offline: bool = False
) -> str | None:
    """Exact commit behind a branch, a tag, or the default branch.

    ``None`` if the repository has no ``config.json``, which is how the commit is looked up.
    """
    if revision and COMMIT_HASH.fullmatch(revision):
        return revision
    errors = require("huggingface_hub.errors", extra="huggingface", feature="Hugging Face Hub")
    with translate_errors(repo_id, revision):
        try:
            path = _hub().hf_hub_download(
                repo_id, "config.json", revision=revision, local_files_only=offline
            )
        except errors.LocalEntryNotFoundError:
            raise
        except errors.EntryNotFoundError:
            return None
    commit = Path(path).parent.name
    return commit if COMMIT_HASH.fullmatch(commit) else None


def cached_models(*, cache_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Models usable offline, with their size and commits."""
    hub = _hub()
    try:
        cache = hub.scan_cache_dir(cache_dir)
    except hub.errors.CacheNotFound:
        return []
    return sorted(
        (
            {
                "id": repo.repo_id,
                "size_bytes": repo.size_on_disk,
                "commits": sorted(revision.commit_hash for revision in repo.revisions),
            }
            for repo in cache.repos
            if repo.repo_type == "model"
        ),
        key=lambda repo: str(repo["id"]),
    )


def fingerprint(directory: str | Path) -> str:
    """Identify a local model directory.

    Files up to 16 MB are hashed completely; larger ones by size, first, and last megabyte.
    """
    root = Path(directory)
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        size = path.stat().st_size
        digest.update(f"{path.relative_to(root).as_posix()}\0{size}\0".encode())
        with path.open("rb") as handle:
            if size <= _WHOLE_FILE:
                digest.update(handle.read())
            else:
                digest.update(handle.read(_EDGE))
                handle.seek(-_EDGE, 2)
                digest.update(handle.read())
    return f"local-{digest.hexdigest()[:12]}"
