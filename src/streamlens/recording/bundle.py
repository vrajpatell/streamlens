"""Portable session bundles (``.slens``): a ZIP archive with checksums and strict validation."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import zipfile
import zlib
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from streamlens._version import __version__
from streamlens.errors import BundleError
from streamlens.recording.session import Session
from streamlens.recording.store import Store
from streamlens.schemas.records import Annotation, FrameRecord, SessionRecord
from streamlens.utils import new_id, utc_now

BUNDLE_FORMAT = "streamlens-session"
BUNDLE_VERSION = 1

MAX_ENTRIES = 1_000_000
MAX_JSON_BYTES = 256 * 1024 * 1024
MAX_BLOB_BYTES = 512 * 1024 * 1024
DEFAULT_MAX_TOTAL = 8 * 1024 * 1024 * 1024
_BLOB_NAME = re.compile(r"blobs/([0-9a-f]{64})")


def export_bundle(
    session: Session, path: str | Path | None = None, *, include_inputs: bool = True
) -> Path:
    """Write ``session`` to a bundle. ``include_inputs=False`` strips raw inputs for sharing."""
    record = session.record.model_copy(deep=True)
    target = (
        Path(path) if path is not None else Path(f"{_safe_name(record.name)}-{record.id}.slens")
    )
    if target.is_dir():
        target = target / f"{_safe_name(record.name)}-{record.id}.slens"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not include_inputs:
        record.inputs_recorded = False
    descriptor, temporary = tempfile.mkstemp(dir=target.parent, prefix=".slens-")
    os.close(descriptor)
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
            blobs: dict[str, None] = {}
            hasher = hashlib.sha256()
            count = 0
            with archive.open("frames.jsonl", "w", force_zip64=True) as handle:
                for frame in session.store.iter_frames(session.id):
                    if not include_inputs:
                        frame.input = None
                    for ref in (frame.input, frame.output):
                        if ref is not None and ref.sha256 is not None:
                            blobs[ref.sha256] = None
                    line = frame.model_dump_json(exclude_none=True).encode() + b"\n"
                    hasher.update(line)
                    handle.write(line)
                    count += 1
            digests = {"frames.jsonl": hasher.hexdigest()}
            for name, content in (
                ("session.json", record.model_dump_json(indent=2).encode()),
                (
                    "annotations.json",
                    json.dumps([a.model_dump() for a in session.annotations()]).encode(),
                ),
            ):
                archive.writestr(name, content)
                digests[name] = hashlib.sha256(content).hexdigest()
            for sha256 in blobs:
                archive.writestr(
                    zipfile.ZipInfo(f"blobs/{sha256}"),
                    session.store.read_blob(sha256),
                    zipfile.ZIP_STORED,  # payloads are already compressed
                )
            manifest = {
                "format": BUNDLE_FORMAT,
                "version": BUNDLE_VERSION,
                "created_by": f"streamlens {__version__}",
                "created_at": utc_now(),
                "session_id": record.id,
                "frames": count,
                "blobs": len(blobs),
                "digests": digests,
            }
            archive.writestr("manifest.json", json.dumps(manifest, indent=2))
        os.replace(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return target


def import_bundle(
    path: str | Path,
    *,
    store: Store | str | Path | None = None,
    name: str | None = None,
    max_total_bytes: int = DEFAULT_MAX_TOTAL,
) -> Session:
    """Validate a bundle from an untrusted source and add it to the store.

    Nothing is extracted by path: entries must match a fixed list of names, sizes are bounded
    while reading, and every checksum is verified before the session becomes visible.
    """
    destination = store if isinstance(store, Store) else Store(store)
    try:
        archive = zipfile.ZipFile(path)
    except FileNotFoundError:
        raise BundleError(f"Bundle not found: {path}") from None
    except (zipfile.BadZipFile, OSError) as exc:
        raise BundleError(f"{Path(path).name} is not a session bundle: {exc}") from exc
    with archive:
        try:
            return _import(archive, destination, name, max_total_bytes)
        except (
            zipfile.BadZipFile,
            zlib.error,
            RuntimeError,
            NotImplementedError,
            EOFError,
        ) as exc:
            raise BundleError(f"The bundle is damaged: {exc}") from exc
        except (ValidationError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BundleError(f"The bundle contains invalid data: {exc}") from exc


def _import(archive: zipfile.ZipFile, store: Store, name: str | None, limit: int) -> Session:
    entries = archive.infolist()
    if len(entries) > MAX_ENTRIES:
        raise BundleError(f"The bundle has more than {MAX_ENTRIES} entries.")
    names = [entry.filename for entry in entries]
    if len(set(names)) != len(names):
        raise BundleError("The bundle contains duplicate entries.")
    fixed = {"manifest.json", "session.json", "frames.jsonl", "annotations.json"}
    for entry_name in names:
        if entry_name not in fixed and not _BLOB_NAME.fullmatch(entry_name):
            raise BundleError(f"The bundle contains an unexpected entry: {entry_name[:200]!r}.")
    if missing := fixed - set(names):
        raise BundleError(f"The bundle is incomplete; missing {', '.join(sorted(missing))}.")
    if sum(entry.file_size for entry in entries) > limit:
        raise BundleError(
            f"The bundle expands to more than {limit} bytes.",
            hint="Pass a larger max_total_bytes if you trust its origin.",
        )

    manifest = json.loads(_read(archive, "manifest.json", 1024 * 1024))
    if not isinstance(manifest, dict) or manifest.get("format") != BUNDLE_FORMAT:
        raise BundleError("The file is not a StreamLens session bundle.")
    version = manifest.get("version")
    if version != BUNDLE_VERSION:
        raise BundleError(
            f"Bundle version {version!r} is not supported (expected {BUNDLE_VERSION}).",
            hint="Upgrade StreamLens to import newer bundles.",
        )
    digests: Any = manifest.get("digests")
    if not isinstance(digests, dict):
        raise BundleError("The bundle manifest has no checksums.")

    documents = {}
    for document in ("session.json", "frames.jsonl", "annotations.json"):
        data = _read(archive, document, MAX_JSON_BYTES)
        if hashlib.sha256(data).hexdigest() != digests.get(document):
            raise BundleError(f"Checksum mismatch in {document}; the bundle was altered.")
        documents[document] = data

    record = SessionRecord.model_validate_json(documents["session.json"])
    frames = [
        FrameRecord.model_validate_json(line)
        for line in documents["frames.jsonl"].splitlines()
        if line.strip()
    ]
    if len(frames) != manifest.get("frames"):
        raise BundleError("The frame count does not match the manifest.")
    if len({frame.seq for frame in frames}) != len(frames):
        raise BundleError("The bundle contains duplicate frame numbers.")
    notes = [Annotation.model_validate(a) for a in json.loads(documents["annotations.json"])]

    available = {match.group(1) for n in names if (match := _BLOB_NAME.fullmatch(n))}
    sizes: dict[str, int] = {}
    store._prepare()
    for frame in frames:
        for ref in (frame.input, frame.output):
            if ref is None or ref.sha256 is None:
                continue
            if ref.sha256 not in available:
                raise BundleError(f"Frame {frame.seq} refers to a payload that is not included.")
            if ref.sha256 not in sizes:
                data = _read(archive, f"blobs/{ref.sha256}", MAX_BLOB_BYTES)
                if hashlib.sha256(data).hexdigest() != ref.sha256:
                    raise BundleError(f"Payload of frame {frame.seq} is damaged.")
                store.write_blob(data)
                sizes[ref.sha256] = len(data)
            ref.size = sizes[ref.sha256]

    imported = record.model_copy(
        update={
            "id": new_id("s-"),  # never overwrite an existing session
            "name": name or record.name,
            "kind": "import",
            "parent_id": None,
            # Nothing writes to the copy, so it cannot be in progress.
            "status": "interrupted" if record.status == "recording" else record.status,
            "frames": len(frames),
            "tags": [*record.tags, f"imported-from:{record.id}"],
        }
    )
    with store._db() as db, store.transaction(db):
        store.save_session(db, imported)
        for frame in frames:
            store.save_frame(db, imported.id, frame)
        for note in notes:
            store.add_annotation(imported.id, note.text, seq=note.seq, value=note.value, db=db)
        imported.storage_bytes = store.session_size(db, imported.id)
        store.save_session(db, imported)
    return Session(store, imported)


def _read(archive: zipfile.ZipFile, name: str, limit: int) -> bytes:
    """Read at most ``limit`` bytes regardless of what the ZIP header claims."""
    with archive.open(name) as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise BundleError(f"{name} is larger than the {limit} byte limit.")
    return data


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-.")[:60] or "session"
