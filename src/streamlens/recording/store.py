"""Session storage: SQLite for indexed metadata, content-addressed files for payloads.

Layout under the root directory::

    streamlens.db          sessions, frames, annotations, blob references
    blobs/ab/abcdef...     payload bytes named by their SHA-256

Identical payloads are stored once, so replays share the inputs of the original session.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sqlite3
import tempfile
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from streamlens.config import home_dir
from streamlens.errors import (
    CorruptSessionError,
    RecordingError,
    SessionNotFoundError,
)
from streamlens.outputs.codec import JSON, TEXT, decode_from_storage, encode_for_storage
from streamlens.schemas.records import (
    Annotation,
    FrameRecord,
    PayloadRef,
    SessionRecord,
)
from streamlens.utils import utc_now

if TYPE_CHECKING:
    from streamlens.plugins import BlobBackend
    from streamlens.recording.session import Session

DB_VERSION = 1
#: How long to wait for another connection that is writing.
BUSY_SECONDS = 30.0
INLINE_LIMIT = 16 * 1024
#: A session that stopped updating for this long while "recording" was interrupted.
STALE_AFTER = 30.0

_SCHEMA = """
CREATE TABLE sessions (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    status TEXT NOT NULL,
    kind TEXT NOT NULL,
    stream TEXT NOT NULL,
    parent_id TEXT,
    created_at TEXT NOT NULL,
    updated_at REAL NOT NULL,
    frames INTEGER NOT NULL DEFAULT 0,
    storage_bytes INTEGER NOT NULL DEFAULT 0,
    duration_s REAL,
    record TEXT NOT NULL
);
CREATE INDEX sessions_name ON sessions (name, created_at);
CREATE TABLE frames (
    session_id TEXT NOT NULL REFERENCES sessions (id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    status TEXT NOT NULL,
    processing_ms REAL,
    record TEXT NOT NULL,
    PRIMARY KEY (session_id, seq)
) WITHOUT ROWID;
CREATE INDEX frames_status ON frames (session_id, status);
CREATE TABLE blobs (sha256 TEXT PRIMARY KEY, size INTEGER NOT NULL) WITHOUT ROWID;
CREATE TABLE blob_refs (
    session_id TEXT NOT NULL REFERENCES sessions (id) ON DELETE CASCADE,
    sha256 TEXT NOT NULL REFERENCES blobs (sha256),
    PRIMARY KEY (session_id, sha256)
) WITHOUT ROWID;
CREATE INDEX blob_refs_sha ON blob_refs (sha256);
CREATE TABLE annotations (
    id INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions (id) ON DELETE CASCADE,
    seq INTEGER,
    text TEXT NOT NULL,
    value TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX annotations_session ON annotations (session_id, seq);
"""

SORT_COLUMNS = {
    "created": "created_at",
    "name": "name",
    "frames": "frames",
    "size": "storage_bytes",
    "duration": "duration_s",
}


@dataclass
class VerificationReport:
    """Result of an integrity check."""

    session_id: str
    frames: int = 0
    payloads: int = 0
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


class FileBlobs:
    """Default payload backend: one file per content hash, written atomically."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def path(self, sha256: str) -> Path:
        return self.directory / sha256[:2] / sha256

    def write(self, sha256: str, data: bytes) -> None:
        path = self.path(sha256)
        if path.exists():
            os.utime(path)  # protects it from a concurrent garbage collection
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(data)
            os.replace(temporary, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(temporary)
            raise

    def read(self, sha256: str) -> bytes:
        return self.path(sha256).read_bytes()

    def delete(self, sha256: str) -> None:
        self.path(sha256).unlink(missing_ok=True)

    def collect_garbage(self, known: set[str], *, min_age: float) -> int:
        freed = 0
        cutoff = time.time() - min_age
        for path in self.directory.glob("*/*"):
            if path.name in known:
                continue
            with contextlib.suppress(OSError):
                stat = path.stat()
                if stat.st_mtime < cutoff:
                    path.unlink()
                    freed += stat.st_size
        return freed


def _is_busy(exc: sqlite3.Error) -> bool:
    return getattr(exc, "sqlite_errorcode", 0) & 0xFF == sqlite3.SQLITE_BUSY


def _use_wal(db: sqlite3.Connection) -> None:
    """Switch to write-ahead logging, which lets readers and writers work at the same time.

    When several connections open a new store at once, SQLite refuses this switch immediately
    instead of waiting for its busy timeout, so wait here.
    """
    deadline = time.monotonic() + BUSY_SECONDS
    while True:
        try:
            db.execute("PRAGMA journal_mode = WAL")
            return
        except sqlite3.OperationalError as exc:
            if not _is_busy(exc) or time.monotonic() > deadline:
                raise
            time.sleep(0.005)


class Store:
    """A directory of recorded sessions. Safe for concurrent readers and writers."""

    def __init__(self, root: str | Path | None = None, *, blobs: BlobBackend | None = None) -> None:
        self.root = Path(root).expanduser() if root is not None else home_dir()
        self.blobs: BlobBackend = blobs or FileBlobs(self.root / "blobs")
        self._ready = False

    def __repr__(self) -> str:
        return f"Store({str(self.root)!r})"

    # -- connections ---------------------------------------------------------------------

    def _prepare(self) -> None:
        if self._ready:
            return
        try:
            self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
            if os.name == "posix":
                self.root.chmod(0o700)  # recordings may be sensitive
        except OSError as exc:
            raise RecordingError(
                f"Cannot create the session store at {self.root}: {exc}",
                hint="Set STREAMLENS_HOME to a writable directory.",
            ) from exc
        with contextlib.closing(self.connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                for statement in _SCHEMA.split(";"):
                    if statement.strip():
                        db.execute(statement)
                db.execute(f"PRAGMA user_version = {DB_VERSION}")
            elif version > DB_VERSION:
                db.execute("ROLLBACK")
                raise RecordingError(
                    f"The session store uses schema {version}; this version supports {DB_VERSION}.",
                    hint="Upgrade StreamLens, or point STREAMLENS_HOME to another directory.",
                )
            db.execute("COMMIT")
        self._ready = True

    def connect(self) -> sqlite3.Connection:
        """Open a new connection. The caller closes it; connections are never shared."""
        try:
            db = sqlite3.connect(
                self.root / "streamlens.db", timeout=BUSY_SECONDS, isolation_level=None
            )
            _use_wal(db)
            db.execute("PRAGMA synchronous = NORMAL")
            db.execute("PRAGMA foreign_keys = ON")
        except sqlite3.DatabaseError as exc:
            if _is_busy(exc):
                raise RecordingError(
                    f"The session store at {self.root} is locked by another program.",
                    hint="Close the program that keeps streamlens.db open, then try again.",
                ) from exc
            raise CorruptSessionError(
                f"Cannot open {self.root / 'streamlens.db'}: {exc}",
                hint="Restore the file from a backup or move it aside to start a new store.",
            ) from exc
        return db

    @contextlib.contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        self._prepare()
        db = self.connect()
        try:
            yield db
        finally:
            db.close()

    @contextlib.contextmanager
    def transaction(self, db: sqlite3.Connection) -> Iterator[None]:
        db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            db.execute("ROLLBACK")
            raise
        db.execute("COMMIT")

    # -- payloads ------------------------------------------------------------------------

    def write_blob(self, data: bytes) -> str:
        """Store bytes and return their content hash. Existing content is reused."""
        sha256 = hashlib.sha256(data).hexdigest()
        self.blobs.write(sha256, data)
        return sha256

    def read_blob(self, sha256: str) -> bytes:
        if len(sha256) != 64 or not all(c in "0123456789abcdef" for c in sha256):
            raise CorruptSessionError(f"Invalid payload reference {sha256[:80]!r}.")
        try:
            data = self.blobs.read(sha256)
        except (FileNotFoundError, KeyError) as exc:
            raise CorruptSessionError(f"Payload {sha256[:12]} is missing from the store.") from exc
        if hashlib.sha256(data).hexdigest() != sha256:
            raise CorruptSessionError(
                f"Payload {sha256[:12]} does not match its checksum.",
                hint="Run 'streamlens sessions verify' to list all damaged frames.",
            )
        return data

    def put_payload(
        self, kind: str, value: Any, encoded: tuple[str, bytes] | None = None
    ) -> PayloadRef:
        """Store a value, preferring its original encoded bytes when available."""
        if encoded is not None:
            (media_type, data), meta = encoded, {}
            shape = getattr(value, "shape", None)
            if shape is not None:
                meta = {"shape": list(shape)}
        else:
            media_type, data, meta = encode_for_storage(kind, value)
        if len(data) <= INLINE_LIMIT and media_type in (JSON, TEXT):
            inline = json.loads(data) if media_type == JSON else data.decode()
            return PayloadRef(
                kind=kind, media_type=media_type, size=len(data), inline=inline, meta=meta
            )
        return PayloadRef(
            kind=kind,
            media_type=media_type,
            size=len(data),
            sha256=self.write_blob(data),
            meta=meta,
        )

    def get_payload(self, ref: PayloadRef) -> Any:
        if ref.sha256 is None:
            return ref.inline
        return decode_from_storage(ref.kind, ref.media_type, self.read_blob(ref.sha256), ref.meta)

    # -- writing -------------------------------------------------------------------------

    def save_session(self, db: sqlite3.Connection, record: SessionRecord) -> None:
        db.execute(
            """INSERT INTO sessions (id, name, status, kind, stream, parent_id, created_at,
                   updated_at, frames, storage_bytes, duration_s, record)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT (id) DO UPDATE SET name = excluded.name, status = excluded.status,
                   updated_at = excluded.updated_at, frames = excluded.frames,
                   storage_bytes = excluded.storage_bytes, duration_s = excluded.duration_s,
                   record = excluded.record""",
            (
                record.id, record.name, record.status, record.kind, record.stream,
                record.parent_id, record.created_at, time.time(), record.frames,
                record.storage_bytes, record.duration_s, record.model_dump_json(),
            ),
        )  # fmt: skip

    def save_frame(self, db: sqlite3.Connection, session_id: str, frame: FrameRecord) -> None:
        for ref in (frame.input, frame.output):
            if ref is not None and ref.sha256 is not None:
                db.execute(
                    "INSERT OR IGNORE INTO blobs (sha256, size) VALUES (?, ?)",
                    (ref.sha256, ref.size),
                )
                db.execute(
                    "INSERT OR IGNORE INTO blob_refs (session_id, sha256) VALUES (?, ?)",
                    (session_id, ref.sha256),
                )
        db.execute(
            "INSERT OR REPLACE INTO frames (session_id, seq, status, processing_ms, record) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                session_id,
                frame.seq,
                frame.status,
                frame.timing.processing_ms if frame.timing else None,
                frame.model_dump_json(exclude_none=True),
            ),
        )

    def touch(self, db: sqlite3.Connection, session_id: str) -> None:
        db.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (time.time(), session_id))

    def session_size(self, db: sqlite3.Connection, session_id: str) -> int:
        """Bytes attributable to a session, counting shared payloads in full."""
        blobs = db.execute(
            "SELECT COALESCE(SUM(size), 0) FROM blob_refs JOIN blobs USING (sha256) "
            "WHERE session_id = ?",
            (session_id,),
        ).fetchone()[0]
        rows = db.execute(
            "SELECT COALESCE(SUM(LENGTH(record)), 0) FROM frames WHERE session_id = ?",
            (session_id,),
        ).fetchone()[0]
        return int(blobs + rows)

    def add_annotation(
        self,
        session_id: str,
        text: str,
        *,
        seq: int | None = None,
        value: Any = None,
        db: sqlite3.Connection | None = None,
    ) -> Annotation:
        created = utc_now()
        encoded = None if value is None else json.dumps(value)
        with contextlib.nullcontext(db) if db is not None else self._db() as connection:
            try:
                cursor = connection.execute(
                    "INSERT INTO annotations (session_id, seq, text, value, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (session_id, seq, text, encoded, created),
                )
            except sqlite3.IntegrityError as exc:
                raise _not_found(session_id) from exc
        return Annotation(id=cursor.lastrowid, seq=seq, text=text, value=value, created_at=created)

    # -- reading -------------------------------------------------------------------------

    def get_record(self, session_id: str) -> SessionRecord:
        with self._db() as db:
            row = db.execute(
                "SELECT record, updated_at FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
        if row is None:
            raise _not_found(session_id)
        return _load_record(*row)

    def list_records(
        self,
        *,
        query: str | None = None,
        status: str | None = None,
        kind: str | None = None,
        stream: str | None = None,
        parent_id: str | None = None,
        sort: str = "created",
        descending: bool = True,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[SessionRecord], int]:
        """Return a page of sessions and the total number of matches."""
        clauses, values = ["1 = 1"], list[Any]()
        if query:
            escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            clauses.append(
                "(name LIKE ? ESCAPE '\\' OR id LIKE ? ESCAPE '\\' OR stream LIKE ? ESCAPE '\\')"
            )
            values += [f"%{escaped}%"] * 3
        for column, wanted in (("kind", kind), ("stream", stream), ("parent_id", parent_id)):
            if wanted:
                clauses.append(f"{column} = ?")
                values.append(wanted)
        if status == "interrupted":
            clauses.append("(status = 'interrupted' OR (status = 'recording' AND updated_at < ?))")
            values.append(time.time() - STALE_AFTER)
        elif status:
            clauses.append("status = ?")
            values.append(status)
        where = " AND ".join(clauses)
        order = SORT_COLUMNS.get(sort, "created_at")
        direction = "DESC" if descending else "ASC"
        # Identifiers above come from constants; user input is always bound.
        with self._db() as db:
            total = db.execute(f"SELECT COUNT(*) FROM sessions WHERE {where}", values).fetchone()  # noqa: S608
            rows = db.execute(
                f"SELECT record, updated_at FROM sessions WHERE {where} "  # noqa: S608
                f"ORDER BY {order} {direction}, id {direction} LIMIT ? OFFSET ?",
                [*values, limit, offset],
            ).fetchall()
        return [_load_record(*row) for row in rows], int(total[0])

    def sessions(self, **filters: Any) -> list[Session]:
        """Recorded sessions, newest first."""
        from streamlens.recording.session import Session

        return [Session(self, record) for record in self.list_records(**filters)[0]]

    def resolve(self, id_or_name: str) -> SessionRecord:
        """Find a session by id, by name (newest wins), or by unambiguous id prefix."""
        with self._db() as db:
            for sql, value in (
                ("SELECT id FROM sessions WHERE id = ?", id_or_name),
                (
                    "SELECT id FROM sessions WHERE name = ? "
                    "ORDER BY created_at DESC, id DESC LIMIT 1",
                    id_or_name,
                ),
            ):
                row = db.execute(sql, (value,)).fetchone()
                if row:
                    return self.get_record(row[0])
            if len(id_or_name) >= 4:
                matches = db.execute(
                    "SELECT id FROM sessions WHERE substr(id, 1, ?) = ? LIMIT 2",
                    (len(id_or_name), id_or_name),
                ).fetchall()
                if len(matches) == 1:
                    return self.get_record(matches[0][0])
        raise _not_found(id_or_name)

    def iter_frames(
        self,
        session_id: str,
        *,
        start: int | None = None,
        end: int | None = None,
        status: str | Sequence[str] | None = None,
        limit: int | None = None,
        batch: int = 500,
    ) -> Iterator[FrameRecord]:
        """Yield frames by sequence number; ``start`` is inclusive and ``end`` exclusive."""
        cursor = start if start is not None else -(2**62)
        stop = end if end is not None else 2**62
        remaining = limit if limit is not None else 2**62
        statuses = [status] if isinstance(status, str) else list(status or ())
        condition = f" AND status IN ({','.join('?' * len(statuses))})" if statuses else ""
        while remaining > 0:
            with self._db() as db:  # no connection stays open between batches
                rows = db.execute(
                    "SELECT seq, record FROM frames WHERE session_id = ? AND seq >= ? "  # noqa: S608
                    f"AND seq < ?{condition} ORDER BY seq LIMIT ?",
                    [session_id, cursor, stop, *statuses, min(batch, remaining)],
                ).fetchall()
            for seq, raw in rows:
                try:
                    yield FrameRecord.model_validate_json(raw)
                except ValueError as exc:
                    raise CorruptSessionError(
                        f"Frame {seq} of session {session_id} is unreadable."
                    ) from exc
            if len(rows) < min(batch, remaining):
                return
            remaining -= len(rows)
            cursor = rows[-1][0] + 1

    def last_seq(self, session_id: str) -> int:
        """The highest frame number of a session, or -1 when it has no frames."""
        with self._db() as db:
            row = db.execute(
                "SELECT MAX(seq) FROM frames WHERE session_id = ?", (session_id,)
            ).fetchone()
        return -1 if row[0] is None else int(row[0])

    def annotations(self, session_id: str) -> list[Annotation]:
        with self._db() as db:
            rows = db.execute(
                "SELECT id, seq, text, value, created_at FROM annotations "
                "WHERE session_id = ? ORDER BY id",
                (session_id,),
            ).fetchall()
        return [
            Annotation(
                id=row[0],
                seq=row[1],
                text=row[2],
                value=json.loads(row[3]) if row[3] is not None else None,
                created_at=row[4],
            )
            for row in rows
        ]

    # -- maintenance ---------------------------------------------------------------------

    def verify(self, session_id: str) -> VerificationReport:
        """Check metadata, sequence, and the checksum of every payload."""
        record = self.get_record(session_id)
        report = VerificationReport(session_id)
        if record.status == "interrupted":
            report.problems.append("Recording was interrupted; the last frames may be missing.")
        checked: set[str] = set()
        try:
            for frame in self.iter_frames(session_id):
                report.frames += 1
                if frame.status == "pending":
                    report.problems.append(f"Frame {frame.seq} has no result.")
                for side, ref in (("input", frame.input), ("output", frame.output)):
                    if ref is None or ref.sha256 is None or ref.sha256 in checked:
                        continue
                    checked.add(ref.sha256)
                    try:
                        self.read_blob(ref.sha256)
                        report.payloads += 1
                    except CorruptSessionError as exc:
                        report.problems.append(f"Frame {frame.seq} {side}: {exc.message}")
        except CorruptSessionError as exc:
            report.problems.append(exc.message)
        if record.status == "complete" and report.frames != record.frames:
            report.problems.append(f"Expected {record.frames} frames but found {report.frames}.")
        return report

    def delete(self, session_id: str) -> None:
        """Delete a session and any payloads no other session uses."""
        with self._db() as db, self.transaction(db):
            orphans = [
                row[0]
                for row in db.execute(
                    "SELECT sha256 FROM blob_refs r WHERE session_id = ? AND NOT EXISTS "
                    "(SELECT 1 FROM blob_refs o WHERE o.sha256 = r.sha256 "
                    "AND o.session_id <> r.session_id)",
                    (session_id,),
                )
            ]
            cursor = db.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            if cursor.rowcount == 0:
                raise _not_found(session_id)
            db.executemany("DELETE FROM blobs WHERE sha256 = ?", [(s,) for s in orphans])
            # A recorder may be about to reference the same content, so payload files are
            # only removed here when nothing records; collect_garbage() handles the rest.
            if not self._has_active_writer(db):
                for sha256 in orphans:
                    self.blobs.delete(sha256)

    def _has_active_writer(self, db: sqlite3.Connection) -> bool:
        row = db.execute(
            "SELECT 1 FROM sessions WHERE status = 'recording' AND updated_at > ? LIMIT 1",
            (time.time() - STALE_AFTER,),
        ).fetchone()
        return row is not None

    def collect_garbage(self, *, min_age: float = 3600.0) -> int:
        """Remove payload files without a reference. Returns the number of bytes freed.

        Files younger than ``min_age`` seconds are kept because a recorder may still commit
        a reference to them.
        """
        if not isinstance(self.blobs, FileBlobs):
            return 0
        with self._db() as db:
            known = {row[0] for row in db.execute("SELECT sha256 FROM blobs")}
        return self.blobs.collect_garbage(known, min_age=min_age)

    def prune(
        self,
        *,
        max_age_days: float | None = None,
        max_sessions: int | None = None,
        max_bytes: int | None = None,
        dry_run: bool = False,
    ) -> list[SessionRecord]:
        """Apply a retention policy, oldest first. Active recordings are kept."""
        records, _ = self.list_records(limit=10**9)
        candidates = [r for r in records if r.status != "recording"]
        doomed: dict[str, SessionRecord] = {}
        if max_age_days is not None:
            cutoff = datetime.now(UTC) - timedelta(days=max_age_days)
            doomed |= {r.id: r for r in candidates if datetime.fromisoformat(r.created_at) < cutoff}
        if max_sessions is not None:
            doomed |= {r.id: r for r in candidates[max_sessions:]}
        if max_bytes is not None:
            total = 0
            for item in candidates:
                total += item.storage_bytes
                if total > max_bytes:
                    doomed[item.id] = item
        selected = sorted(doomed.values(), key=lambda r: r.created_at)
        if not dry_run:
            for item in selected:
                self.delete(item.id)
        return selected


SessionStatusFilter = Literal["recording", "complete", "interrupted", "failed"]


def _load_record(raw: str, updated_at: float) -> SessionRecord:
    try:
        record = SessionRecord.model_validate_json(raw)
    except ValueError as exc:
        raise CorruptSessionError("Session metadata is unreadable.") from exc
    if record.status == "recording" and time.time() - updated_at > STALE_AFTER:
        record.status = "interrupted"
    return record


def _not_found(identifier: str) -> SessionNotFoundError:
    return SessionNotFoundError(
        f"No recorded session matches '{identifier}'.",
        hint="List sessions with 'streamlens sessions list' or streamlens.list_sessions().",
    )
