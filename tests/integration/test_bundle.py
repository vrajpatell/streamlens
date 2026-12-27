from __future__ import annotations

import hashlib
import io
import json
import zipfile
from collections.abc import Callable
from pathlib import Path

import pytest

import streamlens as sl
from streamlens.errors import BundleError
from tests.fixtures import baseline, frames


@pytest.fixture
def bundle(store: sl.Store, tmp_path: Path) -> Path:
    with sl.record("My run / 1", store=store) as recording:
        session = recording.run(baseline, source=frames(12), output="predictions")
        recording.annotate("note", seq=3)
    return session.export(tmp_path)


def test_round_trip_into_another_store(bundle: Path, store: sl.Store, tmp_path: Path) -> None:
    assert bundle.name.startswith("My-run-1-") and bundle.suffix == ".slens"
    other = sl.Store(tmp_path / "other")
    imported = sl.import_bundle(bundle, store=other, name="copy")
    original = sl.load_session("My run / 1", store=store)
    assert imported.id != original.id
    assert imported.verify().ok and imported.record.kind == "import"
    assert [a.text for a in imported.annotations()] == ["note"]
    assert original.diff(imported).verdict == "match"
    assert imported.replay(baseline).report.verdict == "match"
    again = sl.import_bundle(bundle, store=other)
    assert again.id != imported.id


def test_export_without_inputs(store: sl.Store, bundle: Path, tmp_path: Path) -> None:
    session = sl.load_session("My run / 1", store=store)
    path = session.export(tmp_path / "x" / "light.slens", include_inputs=False)
    assert not any(n.startswith("blobs/") for n in zipfile.ZipFile(path).namelist())
    imported = sl.import_bundle(path, store=tmp_path / "other")
    assert not imported.record.inputs_recorded
    assert imported.frame(0).input is None


def rewrite(path: Path, change: Callable[[dict[str, bytes]], None]) -> Path:
    with zipfile.ZipFile(path) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    change(entries)
    target = path.with_name("evil.slens")
    with zipfile.ZipFile(target, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return target


def edit_manifest(**values: object) -> Callable[[dict[str, bytes]], None]:
    def change(entries: dict[str, bytes]) -> None:
        entries["manifest.json"] = json.dumps(
            {**json.loads(entries["manifest.json"]), **values}
        ).encode()

    return change


def resign(name: str, data: bytes) -> Callable[[dict[str, bytes]], None]:
    def change(entries: dict[str, bytes]) -> None:
        entries[name] = data
        manifest = json.loads(entries["manifest.json"])
        manifest["digests"][name] = hashlib.sha256(data).hexdigest()
        entries["manifest.json"] = json.dumps(manifest).encode()

    return change


def damage_blob(entries: dict[str, bytes]) -> None:
    name = next(n for n in entries if n.startswith("blobs/"))
    entries[name] = b"tampered"


def remove_blob(entries: dict[str, bytes]) -> None:
    del entries[next(n for n in entries if n.startswith("blobs/"))]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda e: e.update({"../../etc/passwd": b"x"}), "unexpected entry"),
        (lambda e: e.update({"/abs": b"x"}), "unexpected entry"),
        (lambda e: e.update({"blobs/" + "A" * 64: b"x"}), "unexpected entry"),
        (lambda e: e.update({"model.pkl": b"x"}), "unexpected entry"),
        (lambda e: e.pop("session.json"), "missing session.json"),
        (lambda e: e.update({"frames.jsonl": e["frames.jsonl"] + b" "}), "Checksum mismatch"),
        (edit_manifest(version=2), "version 2 is not supported"),
        (edit_manifest(format="zip"), "not a StreamLens"),
        (edit_manifest(digests=None), "no checksums"),
        (edit_manifest(frames=3), "frame count"),
        (resign("session.json", b"{}"), "invalid data"),
        (resign("frames.jsonl", b'{"seq":0,"trace_id":"a"}\n' * 12), "duplicate frame"),
        (resign("annotations.json", b"nope"), "invalid data"),
        (damage_blob, "damaged"),
        (remove_blob, "not included"),
    ],
)
def test_hostile_bundles_are_rejected(
    bundle: Path, tmp_path: Path, change: Callable[[dict[str, bytes]], None], message: str
) -> None:
    other = sl.Store(tmp_path / "victim")
    with pytest.raises(BundleError, match=message):
        sl.import_bundle(rewrite(bundle, change), store=other)
    assert other.sessions() == []
    assert not (tmp_path.parent / "etc").exists()


def test_size_limits(bundle: Path, tmp_path: Path) -> None:
    with pytest.raises(BundleError, match="expands to more than"):
        sl.import_bundle(bundle, store=tmp_path / "v", max_total_bytes=1000)


def test_duplicate_entries_and_non_archives(bundle: Path, tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("manifest.json", "{}")
        with pytest.warns(UserWarning, match="Duplicate"):
            archive.writestr("manifest.json", "{}")
    (tmp_path / "dup.slens").write_bytes(buffer.getvalue())
    with pytest.raises(BundleError, match="duplicate"):
        sl.import_bundle(tmp_path / "dup.slens", store=tmp_path / "v")
    (tmp_path / "text.slens").write_text("hello")
    with pytest.raises(BundleError, match="not a session bundle"):
        sl.import_bundle(tmp_path / "text.slens", store=tmp_path / "v")
    with pytest.raises(BundleError, match="not found"):
        sl.import_bundle(tmp_path / "missing.slens", store=tmp_path / "v")


def test_truncated_archive(bundle: Path, tmp_path: Path) -> None:
    data = bytearray(bundle.read_bytes())
    data[200:260] = b"\0" * 60
    damaged = tmp_path / "damaged.slens"
    damaged.write_bytes(data)
    with pytest.raises(BundleError):
        sl.import_bundle(damaged, store=tmp_path / "v")


def test_a_bundle_made_while_recording_is_not_imported_as_running(
    store: sl.Store, tmp_path: Path
) -> None:
    paths: list[Path] = []

    def export_halfway(value: int) -> int:
        if value == 2:
            paths.append(sl.load_session("running", store=store).export(tmp_path))
        return value

    with sl.record("running", store=store) as recording:
        session = recording.run(export_halfway, source=[0, 1, 2, 3], output="json")
    assert session.record.status == "complete"
    imported = sl.import_bundle(paths[0], store=tmp_path / "other")
    assert imported.record.status == "interrupted"
