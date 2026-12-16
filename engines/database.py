
from __future__ import annotations

import os
import sqlite3
import stat
import time
import uuid
import logging
import math
from pathlib import Path
from contextlib import contextmanager
from typing import Optional, Any

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "monster.sqlite3"

DATA_DIR.mkdir(parents=True, exist_ok=True)

MAX_PROMPT_LENGTH = 4000
MAX_OPEN_JOBS_PER_USER = 10


def _validate_worker_id(worker_id: str) -> None:
    if not isinstance(worker_id, str) or not worker_id.strip():
        raise ValueError("worker_id muss eine nichtleere Zeichenkette sein")


def _validate_job_id(job_id: str) -> None:
    if not isinstance(job_id, str) or not job_id.strip():
        raise ValueError("job_id muss eine nichtleere Zeichenkette sein")


def _validate_user_id(user_id: int) -> None:
    if type(user_id) is not int or user_id <= 0:
        raise ValueError("user_id muss eine positive ganze Zahl sein")


def _resolve_regular_file(path: str | os.PathLike, field_name: str) -> Path:
    raw_path = Path(path)
    try:
        mode = raw_path.lstat().st_mode
    except OSError as exc:
        raise FileNotFoundError(str(raw_path)) from exc
    if not stat.S_ISREG(mode):
        raise ValueError(f"{field_name} muss eine reguläre Datei ohne Symlink sein")
    return raw_path.resolve()


JOB_STATUSES = (
    "queued",
    "processing",
    "completed",
    "failed",
    "cancelled",
)


class DatabaseError(Exception):
    pass


class JobNotFoundError(DatabaseError):
    pass


class WorkerOwnershipError(DatabaseError):
    pass


class _ClosingConnection(sqlite3.Connection):
    """Make context-managed reads release their SQLite file descriptor."""

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.close()


def _connect() -> sqlite3.Connection:
    connection = sqlite3.connect(
        DB_PATH,
        timeout=5,
        isolation_level=None,
        factory=_ClosingConnection,
    )
    try:
        connection.row_factory = sqlite3.Row
        # SQLite's default is FULL, but make the durability contract explicit for
        # every short-lived connection instead of depending on build defaults.
        connection.execute("PRAGMA synchronous = FULL")
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        return connection
    except BaseException:
        # A disk-full/read-only/I/O failure can occur while applying connection
        # pragmas. The handle is already open at that point and must not leak.
        try:
            connection.close()
        except sqlite3.Error:
            logger.exception("SQLite-Verbindung nach Setup-Fehler konnte nicht geschlossen werden")
        raise


def _enable_wal() -> None:
    """Enable persistent WAL mode before migrations/transactions begin."""
    with _connect() as connection:
        row = connection.execute("PRAGMA journal_mode = WAL").fetchone()
        mode = str(row[0]).lower() if row else ""
        if mode != "wal":
            raise DatabaseError(
                f"SQLite konnte WAL-Modus nicht aktivieren (journal_mode={mode or 'unknown'})."
            )


@contextmanager
def transaction():
    connection = _connect()
    try:
        connection.execute("BEGIN IMMEDIATE")
        yield connection
        connection.commit()
    except BaseException:
        # Cancellation, storage I/O errors and process-like BaseExceptions must
        # attempt rollback, but a second SQLite failure must not mask the
        # original operation/commit error that explains why the transaction failed.
        try:
            connection.rollback()
        except BaseException:
            logger.exception("SQLite-Rollback nach primärem Transaktionsfehler fehlgeschlagen")
        raise
    finally:
        connection.close()


def initialize() -> None:
    # WAL allows status readers to continue while a worker commits. Set it
    # outside BEGIN IMMEDIATE because journal mode cannot change in a transaction.
    _enable_wal()
    with transaction() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'queued',
                prompt TEXT NOT NULL,
                input_path TEXT NOT NULL,
                output_path TEXT,
                worker_id TEXT,
                worker_claim_id TEXT,
                heartbeat_at REAL,
                priority INTEGER NOT NULL DEFAULT 0,
                attempts INTEGER NOT NULL DEFAULT 0,
                max_attempts INTEGER NOT NULL DEFAULT 3,
                error TEXT,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                started_at REAL,
                finished_at REAL,
                CHECK(status IN (
                    'queued',
                    'processing',
                    'completed',
                    'failed',
                    'cancelled'
                ))
            )
        """)

        db.execute("""
            CREATE INDEX IF NOT EXISTS idx_jobs_status_created
            ON jobs(status, created_at)
        """)

        db.execute("""
            CREATE INDEX IF NOT EXISTS idx_jobs_user_status
            ON jobs(user_id, status)
        """)

        # Staged uploads live in process-local Telegram user_data, but cleanup
        # can run in another bot instance. Persist their lease in the shared DB
        # so every instance protects the same files.
        db.execute("""
            CREATE TABLE IF NOT EXISTS staged_uploads (
                path TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                expires_at REAL NOT NULL
            )
        """)
        db.execute("""
            CREATE INDEX IF NOT EXISTS idx_staged_uploads_expiry
            ON staged_uploads(expires_at)
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS schema_version (
                version INTEGER NOT NULL
            )
        """)

        versions = db.execute(
            "SELECT version FROM schema_version ORDER BY rowid"
        ).fetchall()

        if not versions:
            db.execute(
                "INSERT INTO schema_version(version) VALUES (?)",
                (1,),
            )
            versions = db.execute(
                "SELECT version FROM schema_version ORDER BY rowid"
            ).fetchall()

        # This table is a singleton, but its legacy schema has no key or
        # CHECK constraint. Refuse ambiguous/corrupt state before any DDL
        # migration can rewrite every row and accidentally downgrade a newer
        # version hidden behind an older duplicate.
        if len(versions) != 1:
            raise DatabaseError("Ungültige schema_version: genau ein Eintrag erforderlich")

        current = versions[0]["version"]
        if type(current) is not int or current not in (1, 2, 3, 4):
            raise DatabaseError("Unbekannte oder ungültige Datenbankversion")

        if current < 2:
            columns = {row["name"] for row in db.execute("PRAGMA table_info(jobs)").fetchall()}
            additions = [
                ("delivery_status", "TEXT NOT NULL DEFAULT 'not_ready'"),
                ("delivery_attempts", "INTEGER NOT NULL DEFAULT 0"),
                ("max_delivery_attempts", "INTEGER NOT NULL DEFAULT 5"),
                ("delivery_worker_id", "TEXT"),
                ("delivery_heartbeat_at", "REAL"),
                ("next_delivery_at", "REAL"),
                ("delivery_error", "TEXT"),
            ]
            for name, definition in additions:
                if name not in columns:
                    db.execute(f"ALTER TABLE jobs ADD COLUMN {name} {definition}")
            db.execute("""
                CREATE INDEX IF NOT EXISTS idx_jobs_delivery
                ON jobs(delivery_status, next_delivery_at)
            """)
            db.execute("UPDATE schema_version SET version = 2")

        if current < 3:
            columns = {row["name"] for row in db.execute("PRAGMA table_info(jobs)").fetchall()}
            for name, definition in (
                ("delivery_quarantined_at", "REAL"),
                ("delivery_quarantine_reason", "TEXT"),
            ):
                if name not in columns:
                    db.execute(f"ALTER TABLE jobs ADD COLUMN {name} {definition}")
            # Existing v2 installations stored ambiguous Telegram outcomes as
            # ordinary failures. Backfill them so /retrydelivery cannot bypass
            # the new explicit duplicate-risk confirmation after upgrading.
            db.execute("""
                UPDATE jobs
                SET delivery_status='quarantined',
                    delivery_quarantined_at=COALESCE(updated_at, created_at, 0),
                    delivery_quarantine_reason=delivery_error
                WHERE delivery_status='failed'
                  AND delivery_error IS NOT NULL
                  AND (
                    delivery_error LIKE '%manuelle Prüfung vor erneutem Senden erforderlich%'
                    OR delivery_error LIKE '%manuelle Prüfung erforderlich%'
                  )
            """)
            db.execute("UPDATE schema_version SET version = 3")

        if current < 4:
            columns = {row["name"] for row in db.execute("PRAGMA table_info(jobs)").fetchall()}
            if "worker_claim_id" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN worker_claim_id TEXT")
            db.execute("UPDATE jobs SET worker_claim_id = NULL WHERE status != 'processing'")
            db.execute("UPDATE schema_version SET version = 4")



def create_job(
    user_id: int,
    prompt: str,
    input_path: Optional[str] = None,
    priority: int = 0,
    max_attempts: int = 3,
    require_staged_upload: bool = False,
) -> str:
    _validate_user_id(user_id)
    if not isinstance(prompt, str):
        raise ValueError("Prompt muss eine Zeichenkette sein")
    if type(priority) is not int:
        raise ValueError("priority muss eine ganze Zahl sein")
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError("max_attempts muss eine positive ganze Zahl sein")
    if type(require_staged_upload) is not bool:
        raise ValueError("require_staged_upload muss boolesch sein")
    if input_path is not None and not isinstance(input_path, (str, os.PathLike)):
        raise ValueError("input_path muss ein gültiger Dateipfad sein")

    prompt = prompt.strip()
    input_file = (
        _resolve_regular_file(input_path, "input_path")
        if input_path else None
    )

    if not prompt:
        raise ValueError("Prompt darf nicht leer sein")

    if len(prompt) > MAX_PROMPT_LENGTH:
        raise ValueError("Prompt darf maximal 4000 Zeichen haben")

    if input_file is not None and not input_file.is_file():
        raise FileNotFoundError(str(input_file))

    job_id = uuid.uuid4().hex
    now = time.time()

    with transaction() as db:
        # Validate/consume the staged-upload lease under the same SQLite write
        # lock as job creation. A competing cleanup instance therefore cannot
        # unlink a file between the lease check and the queued-job insert.
        if require_staged_upload:
            if input_file is None:
                raise ValueError("Ein vorgemerktes Video ist erforderlich")
            staged = db.execute(
                "SELECT user_id, expires_at FROM staged_uploads WHERE path=?",
                (str(input_file),),
            ).fetchone()
            if (
                staged is None
                or staged["user_id"] != user_id
                or staged["expires_at"] <= time.time()
            ):
                raise FileNotFoundError("Das vorgemerkte Video ist abgelaufen; bitte erneut senden")
            if not input_file.is_file():
                raise FileNotFoundError(str(input_file))

        count = db.execute("""
            SELECT COUNT(*) AS total
            FROM jobs
            WHERE user_id = ?
            AND status IN ('queued', 'processing')
        """, (user_id,)).fetchone()["total"]

        if count >= MAX_OPEN_JOBS_PER_USER:
            raise DatabaseError(
                "Maximal 10 offene Jobs pro Benutzer erlaubt"
            )

        db.execute("""
            INSERT INTO jobs (
                id, user_id, status, prompt, input_path,
                priority, max_attempts, created_at, updated_at
            )
            VALUES (?, ?, 'queued', ?, ?, ?, ?, ?, ?)
        """, (
            job_id,
            user_id,
            prompt,
            str(input_file) if input_file else "",
            priority,
            max_attempts,
            now,
            now,
        ))
        if require_staged_upload and input_file is not None:
            db.execute(
                "DELETE FROM staged_uploads WHERE path=? AND user_id=?",
                (str(input_file), user_id),
            )

    return job_id


def register_staged_upload(
    user_id: int, path: str | os.PathLike[str], ttl_seconds: int = 24 * 60 * 60
) -> None:
    """Persist a cross-instance lease for a video staged in Telegram user_data."""
    _validate_user_id(user_id)
    if type(ttl_seconds) is not int or ttl_seconds < 1:
        raise ValueError("ttl_seconds muss eine positive ganze Zahl sein")
    if not isinstance(path, (str, os.PathLike)):
        raise ValueError("Upload-Pfad ist ungültig")
    staged_path = _resolve_regular_file(path, "staged_upload")
    if not staged_path.is_file():
        raise FileNotFoundError(str(staged_path))
    with transaction() as db:
        now = time.time()
        db.execute("DELETE FROM staged_uploads WHERE expires_at <= ?", (now,))
        db.execute(
            "INSERT INTO staged_uploads(path, user_id, expires_at) VALUES (?, ?, ?) "
            "ON CONFLICT(path) DO UPDATE SET user_id=excluded.user_id, expires_at=excluded.expires_at",
            (str(staged_path), user_id, now + ttl_seconds),
        )


def release_staged_upload(path: str | os.PathLike[str], user_id: int | None = None) -> None:
    """Release a staged upload lease after replacement, cancellation, or job creation."""
    if not isinstance(path, (str, os.PathLike)):
        return
    staged_path = str(Path(path).resolve())
    with transaction() as db:
        if user_id is None:
            db.execute("DELETE FROM staged_uploads WHERE path=?", (staged_path,))
        else:
            _validate_user_id(user_id)
            db.execute(
                "DELETE FROM staged_uploads WHERE path=? AND user_id=?",
                (staged_path, user_id),
            )



def wal_checkpoint(mode: str = "PASSIVE") -> dict[str, int]:
    """Run a bounded SQLite WAL checkpoint outside a write transaction.

    The mode is an allow-listed SQL keyword (never caller-interpolated text).
    PASSIVE is the safe default for routine diagnostics; stronger modes are
    available to explicit maintenance callers and may report busy readers.
    """
    if not isinstance(mode, str) or mode.upper() not in {
        "PASSIVE", "FULL", "RESTART", "TRUNCATE"
    }:
        raise ValueError("WAL-Checkpoint-Modus muss PASSIVE, FULL, RESTART oder TRUNCATE sein")
    checkpoint_mode = mode.upper()
    with _connect() as connection:
        row = connection.execute(
            f"PRAGMA wal_checkpoint({checkpoint_mode})"
        ).fetchone()
    if row is None or len(row) != 3:
        raise DatabaseError("SQLite lieferte ein ungültiges WAL-Checkpoint-Ergebnis")
    busy, log_frames, checkpointed_frames = row
    values = (busy, log_frames, checkpointed_frames)
    # SQLite documents (1, -1, -1) as the result when this connection
    # cannot obtain the checkpoint lock because another checkpoint is active.
    # The frame counts are then unavailable, not corrupt. Accept only this
    # exact sentinel combination; all other negative/non-integer values remain
    # errors so unexpected SQLite results cannot be silently hidden.
    integer_values = all(type(value) is int for value in values)
    unavailable_counts = (
        integer_values
        and busy == 1 and log_frames == -1 and checkpointed_frames == -1
    )
    invalid_busy = type(busy) is not int or busy not in (0, 1)
    invalid_counts = (
        not unavailable_counts
        and any(type(value) is not int or value < 0 for value in (log_frames, checkpointed_frames))
    )
    if invalid_busy or invalid_counts:
        # Keep strict validation, but expose the observed values and journal
        # mode so Android/multiprocess anomalies can be diagnosed precisely.
        try:
            with _connect() as diagnostic_connection:
                journal_mode = diagnostic_connection.execute(
                    "PRAGMA journal_mode"
                ).fetchone()
        except Exception as diagnostic_error:
            journal_mode = ("diagnostic-error", repr(diagnostic_error))
        raise DatabaseError(
            "SQLite lieferte ungültige WAL-Checkpoint-Zähler "
            f"(values={tuple(row)!r}, "
            f"types={tuple(type(value).__name__ for value in row)!r}, "
            f"journal_mode={tuple(journal_mode) if journal_mode is not None else None!r})"
        )
    return {
        "busy": busy,
        "log_frames": log_frames,
        "checkpointed_frames": checkpointed_frames,
    }



def get_job(job_id: str) -> Optional[dict]:
    _validate_job_id(job_id)
    with _connect() as db:
        row = db.execute(
            "SELECT * FROM jobs WHERE id = ?",
            (job_id,),
        ).fetchone()

        return dict(row) if row else None


def claim_next_job(worker_id: str) -> Optional[dict]:
    _validate_worker_id(worker_id)

    with transaction() as db:
        # Capture lease timestamps only after BEGIN IMMEDIATE succeeds. A
        # queued SQLite writer must not make a freshly claimed job look stale.
        now = time.time()
        # Defensive repair for legacy/manual rows that were left queued after
        # their retry budget had already been consumed.
        db.execute("""
            UPDATE jobs
            SET status = 'failed',
                worker_id = NULL,
                worker_claim_id = NULL,
                heartbeat_at = NULL,
                updated_at = ?,
                finished_at = ?,
                error = 'Maximale Versuche bereits ausgeschöpft'
            WHERE status = 'queued'
              AND attempts >= max_attempts
        """, (now, now))

        row = db.execute("""
            SELECT id
            FROM jobs
            WHERE status = 'queued'
              AND attempts < max_attempts
            ORDER BY priority DESC, created_at ASC, id ASC
            LIMIT 1
        """).fetchone()

        if row is None:
            return None

        job_id = row["id"]
        claim_id = uuid.uuid4().hex

        result = db.execute("""
            UPDATE jobs
            SET status = 'processing',
                worker_id = ?,
                worker_claim_id = ?,
                heartbeat_at = ?,
                started_at = ?,
                updated_at = ?,
                attempts = attempts + 1,
                error = NULL
            WHERE id = ?
            AND status = 'queued'
        """, (
            worker_id,
            claim_id,
            now,
            now,
            now,
            job_id,
        ))

        if result.rowcount != 1:
            return None

        claimed = db.execute(
            "SELECT * FROM jobs WHERE id = ?",
            (job_id,),
        ).fetchone()

        return dict(claimed)


def heartbeat_job(job_id: str, worker_id: str, claim_id: str | None = None) -> None:
    _validate_job_id(job_id)
    _validate_worker_id(worker_id)
    if claim_id is not None and (not isinstance(claim_id, str) or not claim_id.strip()):
        raise ValueError("claim_id muss eine nichtleere Zeichenkette sein")

    with transaction() as db:
        # Timestamp after lock acquisition so a delayed heartbeat is fresh.
        now = time.time()
        result = db.execute("""
            UPDATE jobs
            SET heartbeat_at = ?,
                updated_at = ?
            WHERE id = ?
            AND worker_id = ?
            AND (? IS NULL OR worker_claim_id = ?)
            AND status = 'processing'
        """, (now, now, job_id, worker_id, claim_id, claim_id))

        if result.rowcount != 1:
            raise WorkerOwnershipError(
                "Worker besitzt diesen Job nicht mehr"
            )


def update_job(
    job_id: str,
    worker_id: str,
    output_path: Optional[str] = None,
    error: Optional[str] = None,
    retry_on_error: bool = True,
    claim_id: str | None = None,
) -> None:
    _validate_job_id(job_id)
    _validate_worker_id(worker_id)
    if claim_id is not None and (not isinstance(claim_id, str) or not claim_id.strip()):
        raise ValueError("claim_id muss eine nichtleere Zeichenkette sein")
    if type(retry_on_error) is not bool:
        raise ValueError("retry_on_error muss boolesch sein")
    if error is not None and not isinstance(error, str):
        raise ValueError("error muss eine Zeichenkette sein")
    if output_path is not None and not isinstance(output_path, (str, os.PathLike)):
        raise ValueError("output_path muss ein gültiger Dateipfad sein")
    if output_path is not None and error is not None:
        raise ValueError("output_path und error dürfen nicht gleichzeitig gesetzt sein")

    now = time.time()

    if output_path is not None:
        output_file = _resolve_regular_file(output_path, "output_path")

        with transaction() as db:
            result = db.execute("""
                UPDATE jobs
                SET status = 'completed',
                    output_path = ?,
                    worker_id = NULL,
                    worker_claim_id = NULL,
                    heartbeat_at = NULL,
                    updated_at = ?,
                    finished_at = ?,
                    delivery_status = 'pending',
                    delivery_attempts = 0,
                    max_delivery_attempts = 5,
                    next_delivery_at = ?,
                    delivery_error = NULL,
                    delivery_worker_id = NULL,
                    delivery_heartbeat_at = NULL
                WHERE id = ?
                AND worker_id = ?
                AND (? IS NULL OR worker_claim_id = ?)
                AND status = 'processing'
            """, (
                str(output_file),
                now,
                now,
                now,
                job_id,
                worker_id,
                claim_id,
                claim_id,
            ))

            if result.rowcount != 1:
                raise WorkerOwnershipError(
                    "Worker besitzt diesen Job nicht mehr"
                )

    elif error is not None:
        with transaction() as db:
            row = db.execute("""
                SELECT attempts, max_attempts
                FROM jobs
                WHERE id = ?
                AND worker_id = ?
                AND (? IS NULL OR worker_claim_id = ?)
                AND status = 'processing'
            """, (job_id, worker_id, claim_id, claim_id)).fetchone()

            if row is None:
                raise WorkerOwnershipError(
                    "Worker besitzt diesen Job nicht mehr"
                )

            retry = retry_on_error and row["attempts"] < row["max_attempts"]

            db.execute("""
                UPDATE jobs
                SET status = ?,
                    error = ?,
                    worker_id = NULL,
                    worker_claim_id = NULL,
                    heartbeat_at = NULL,
                    updated_at = ?,
                    finished_at = ?
                WHERE id = ?
                AND worker_id = ?
                AND (? IS NULL OR worker_claim_id = ?)
                AND status = 'processing'
            """, (
                "queued" if retry else "failed",
                error[:4000],
                now,
                None if retry else now,
                job_id,
                worker_id,
                claim_id,
                claim_id,
            ))
    else:
        raise ValueError("output_path oder error erforderlich")



def complete_job_and_queue_delivery(
    job_id: str,
    worker_id: str,
    output_path: str,
    claim_id: str | None = None,
) -> None:
    """Schliesst einen Job ab und reiht den Versand atomar ein."""
    _validate_job_id(job_id)
    _validate_worker_id(worker_id)
    if claim_id is not None and (not isinstance(claim_id, str) or not claim_id.strip()):
        raise ValueError("claim_id muss eine nichtleere Zeichenkette sein")
    if not isinstance(output_path, (str, os.PathLike)):
        raise ValueError("output_path muss ein gültiger Dateipfad sein")
    output_file = _resolve_regular_file(output_path, "output_path")

    now = time.time()
    with transaction() as db:
        result = db.execute("""
            UPDATE jobs
            SET status = 'completed',
                output_path = ?,
                worker_id = NULL,
                worker_claim_id = NULL,
                heartbeat_at = NULL,
                updated_at = ?,
                finished_at = ?,
                delivery_status = 'pending',
                delivery_attempts = 0,
                max_delivery_attempts = 5,
                next_delivery_at = ?,
                delivery_error = NULL,
                delivery_worker_id = NULL,
                delivery_heartbeat_at = NULL
            WHERE id = ?
              AND worker_id = ?
              AND (? IS NULL OR worker_claim_id = ?)
              AND status = 'processing'
        """, (
            str(output_file),
            now,
            now,
            now,
            job_id,
            worker_id,
            claim_id,
            claim_id,
        ))
        if result.rowcount != 1:
            raise WorkerOwnershipError(
                "Worker besitzt diesen Job nicht mehr"
            )


def cancel_job(job_id: str, user_id: int) -> bool:
    _validate_user_id(user_id)
    if not isinstance(job_id, str) or not job_id.strip():
        raise ValueError("job_id muss eine nichtleere Zeichenkette sein")
    now = time.time()

    with transaction() as db:
        result = db.execute("""
            UPDATE jobs
            SET status = 'cancelled',
                worker_id = NULL,
                worker_claim_id = NULL,
                heartbeat_at = NULL,
                updated_at = ?,
                finished_at = ?
            WHERE id = ?
            AND user_id = ?
            AND status = 'queued'
        """, (now, now, job_id, user_id))

        return result.rowcount == 1



def cancel_job_by_prefix(job_id_prefix: str, user_id: int) -> bool:
    """Cancel one queued job owned by the user using its displayed ID prefix."""
    _validate_user_id(user_id)
    if not isinstance(job_id_prefix, str):
        return False
    prefix = job_id_prefix.lower()
    if not 12 <= len(prefix) <= 32 or any(
        character not in "0123456789abcdef" for character in prefix
    ):
        return False

    with transaction() as db:
        rows = db.execute(
            "SELECT id FROM jobs WHERE user_id = ? AND status = 'queued' "
            "AND id LIKE ? LIMIT 2",
            (user_id, prefix + "%"),
        ).fetchall()
        if len(rows) != 1:
            return False

        now = time.time()
        result = db.execute(
            "UPDATE jobs SET status='cancelled', worker_id=NULL, "
            "worker_claim_id=NULL, heartbeat_at=NULL, updated_at=?, finished_at=? "
            "WHERE id=? AND user_id=? AND status='queued'",
            (now, now, rows[0]["id"], user_id),
        )
        return result.rowcount == 1



def retry_failed_delivery_by_prefix(job_id_prefix: str, user_id: int) -> bool:
    """Requeue one failed delivery owned by the user, resetting its retry budget."""
    _validate_user_id(user_id)
    if not isinstance(job_id_prefix, str):
        return False
    prefix = job_id_prefix.lower()
    if not 12 <= len(prefix) <= 32 or any(
        character not in "0123456789abcdef" for character in prefix
    ):
        return False

    with transaction() as db:
        rows = db.execute(
            "SELECT id, output_path FROM jobs WHERE user_id = ? AND status = 'completed' "
            "AND delivery_status = 'failed' AND output_path IS NOT NULL "
            "AND output_path != '' AND id LIKE ? LIMIT 2",
            (user_id, prefix + "%"),
        ).fetchall()
        if len(rows) != 1:
            return False

        output_path = Path(rows[0]["output_path"])
        try:
            if not stat.S_ISREG(output_path.lstat().st_mode):
                return False
        except OSError:
            return False

        now = time.time()
        result = db.execute(
            "UPDATE jobs SET delivery_status='pending', "
            "delivery_attempts=0, next_delivery_at=?, "
            "delivery_worker_id=NULL, delivery_heartbeat_at=NULL, "
            "delivery_error=NULL, updated_at=? "
            "WHERE id=? AND user_id=? AND status='completed' "
            "AND delivery_status='failed' AND output_path IS NOT NULL",
            (now, now, rows[0]["id"], user_id),
        )
        return result.rowcount == 1


def recover_stale_jobs(timeout_seconds: int = 120) -> int:
    if type(timeout_seconds) is not int or timeout_seconds < 1:
        raise ValueError("Timeout muss eine positive ganze Zahl sein")

    with transaction() as db:
        # A queued SQLite writer may hold the lock beyond the recovery timeout.
        # Take the clock snapshot only after BEGIN IMMEDIATE succeeds, otherwise
        # stale jobs can remain processing until a later recovery pass.
        now = time.time()
        cutoff = now - timeout_seconds
        db.execute("""
            UPDATE jobs
            SET status = CASE
                    WHEN attempts < max_attempts THEN 'queued'
                    ELSE 'failed'
                END,
                worker_id = NULL,
                worker_claim_id = NULL,
                heartbeat_at = NULL,
                updated_at = ?,
                finished_at = CASE
                    WHEN attempts < max_attempts THEN NULL
                    ELSE ?
                END,
                error = 'Worker-Heartbeat abgelaufen'
            WHERE status = 'processing'
            AND (
                heartbeat_at <= ?
                OR (heartbeat_at IS NULL AND updated_at <= ?)
            )
        """, (now, now, cutoff, cutoff))

        return db.execute(
            "SELECT changes()"
        ).fetchone()[0]



def get_job_summary(user_id: int) -> dict[str, dict[str, int]]:
    """Return owner-scoped aggregate counts without loading job prompts or paths."""
    _validate_user_id(user_id)
    with _connect() as db:
        job_rows = db.execute(
            "SELECT status, COUNT(*) AS amount FROM jobs "
            "WHERE user_id = ? GROUP BY status",
            (user_id,),
        ).fetchall()
        delivery_rows = db.execute(
            "SELECT delivery_status, COUNT(*) AS amount FROM jobs "
            "WHERE user_id = ? GROUP BY delivery_status",
            (user_id,),
        ).fetchall()

    return {
        "jobs": {str(row["status"]): int(row["amount"]) for row in job_rows},
        "deliveries": {
            str(row["delivery_status"]): int(row["amount"])
            for row in delivery_rows
        },
    }


def list_jobs(
    user_id: Optional[int] = None,
    status: Optional[str] = None,
    limit: int = 50,
) -> list[dict]:
    if user_id is not None:
        _validate_user_id(user_id)
    if type(limit) is not int or not 1 <= limit <= 500:
        raise ValueError("limit muss eine ganze Zahl zwischen 1 und 500 sein")

    if status is not None and (
        not isinstance(status, str) or status not in JOB_STATUSES
    ):
        raise ValueError("Ungültiger Jobstatus")

    query = "SELECT * FROM jobs WHERE 1=1"
    params: list[Any] = []

    if user_id is not None:
        query += " AND user_id = ?"
        params.append(user_id)

    if status is not None:
        query += " AND status = ?"
        params.append(status)

    query += " ORDER BY created_at DESC, id DESC LIMIT ?"
    params.append(limit)

    with _connect() as db:
        rows = db.execute(query, params).fetchall()
        return [dict(row) for row in rows]



def queue_delivery(job_id: str) -> None:
    """Gibt ein fertig verarbeitetes Video für den Versand frei."""
    if not isinstance(job_id, str) or not job_id.strip():
        raise ValueError("job_id muss eine nichtleere Zeichenkette sein")
    now = time.time()

    with transaction() as db:
        result = db.execute("""
            UPDATE jobs
            SET delivery_status = 'pending',
                delivery_attempts = 0,
                max_delivery_attempts = 5,
                next_delivery_at = ?,
                delivery_error = NULL,
                updated_at = ?
            WHERE id = ?
              AND status = 'completed'
              AND output_path IS NOT NULL
              AND delivery_status = 'not_ready'
        """, (now, now, job_id))

        if result.rowcount != 1:
            raise DatabaseError(
                "Job nicht fertig oder Versandstatus ungueltig"
            )


def claim_next_delivery(worker_id: str):
    """Uebernimmt den naechsten faelligen Versandauftrag."""
    _validate_worker_id(worker_id)

    with transaction() as db:
        # A writer-lock wait must not consume the newly claimed delivery lease.
        now = time.time()
        # Repair legacy or manually altered pending rows whose retry budget
        # is already exhausted; otherwise they remain pending forever.
        db.execute("""
            UPDATE jobs
            SET delivery_status = 'failed',
                delivery_worker_id = NULL,
                delivery_heartbeat_at = NULL,
                next_delivery_at = NULL,
                delivery_error = 'Maximale Versandversuche bereits ausgeschöpft',
                updated_at = ?
            WHERE status = 'completed'
              AND delivery_status = 'pending'
              AND delivery_attempts >= max_delivery_attempts
        """, (now,))

        row = db.execute("""
            SELECT id FROM jobs
            WHERE status = 'completed'
              AND delivery_status = 'pending'
              AND (next_delivery_at IS NULL
                   OR next_delivery_at <= ?)
              AND delivery_attempts < max_delivery_attempts
            ORDER BY next_delivery_at ASC, updated_at ASC, id ASC
            LIMIT 1
        """, (now,)).fetchone()

        if row is None:
            return None

        # Fence each claim, not merely each worker process: after stale recovery
        # and an explicit retry, a late coroutine from the prior attempt must not
        # be able to finish or mutate the new lease from the same process.
        lease_owner = f"{worker_id}:{uuid.uuid4().hex}"
        result = db.execute("""
            UPDATE jobs
            SET delivery_status = 'sending',
                delivery_worker_id = ?,
                delivery_heartbeat_at = ?,
                delivery_attempts = delivery_attempts + 1,
                updated_at = ?
            WHERE id = ?
              AND delivery_status = 'pending'
        """, (lease_owner, now, now, row["id"]))

        if result.rowcount != 1:
            return None

        claimed = db.execute(
            "SELECT * FROM jobs WHERE id = ?",
            (row["id"],)
        ).fetchone()

        return dict(claimed)


def finish_delivery(job_id: str, worker_id: str) -> None:
    """Markiert einen erfolgreich zugestellten Auftrag."""
    _validate_job_id(job_id)
    _validate_worker_id(worker_id)

    with transaction() as db:
        # updated_at drives retention eligibility; capture transition time only
        # after SQLite's write lock is acquired to avoid backdating an ACK.
        now = time.time()
        result = db.execute("""
            UPDATE jobs
            SET delivery_status = 'sent',
                delivery_worker_id = NULL,
                delivery_heartbeat_at = NULL,
                delivery_error = NULL,
                updated_at = ?
            WHERE id = ?
              AND delivery_status = 'sending'
              AND delivery_worker_id = ?
        """, (now, job_id, worker_id))

        if result.rowcount != 1:
            raise WorkerOwnershipError(
                "Versandauftrag gehoert diesem Worker nicht"
            )


def fail_delivery(job_id, worker_id, error, retry_delay_seconds=60, retry_on_error=True):
    _validate_job_id(job_id)
    _validate_worker_id(worker_id)
    if not isinstance(error, str):
        raise ValueError("error muss eine Zeichenkette sein")
    if type(retry_on_error) is not bool:
        raise ValueError("retry_on_error muss boolesch sein")
    if (
        type(retry_delay_seconds) is not int
        or not 0 <= retry_delay_seconds <= 86400
    ):
        raise ValueError(
            "retry_delay_seconds muss eine ganze Zahl zwischen 0 und 86400 Sekunden sein"
        )
    with transaction() as db:
        # Retry delay starts after obtaining the write lock; otherwise lock
        # contention can consume the entire backoff before it is persisted.
        now = time.time()
        row = db.execute(
            "SELECT delivery_attempts, max_delivery_attempts FROM jobs "
            "WHERE id=? AND delivery_status='sending' AND delivery_worker_id=?",
            (job_id, worker_id)
        ).fetchone()
        if row is None:
            raise WorkerOwnershipError("Versandauftrag gehoert diesem Worker nicht")
        retry = retry_on_error and row["delivery_attempts"] < row["max_delivery_attempts"]
        db.execute(
            "UPDATE jobs SET delivery_status=?, next_delivery_at=?, "
            "delivery_worker_id=NULL, delivery_heartbeat_at=NULL, "
            "delivery_error=?, updated_at=? WHERE id=?",
            ("pending" if retry else "failed",
             now + max(0, retry_delay_seconds) if retry else None,
             str(error)[:4000], now, job_id)
        )


def quarantine_delivery(job_id: str, worker_id: str, reason: str) -> None:
    """Fence an ambiguous send so it cannot be retried as an ordinary failure."""
    _validate_job_id(job_id)
    _validate_worker_id(worker_id)
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Quarantänegrund muss eine nichtleere Zeichenkette sein")
    with transaction() as db:
        now = time.time()
        result = db.execute(
            "UPDATE jobs SET delivery_status='quarantined', next_delivery_at=NULL, "
            "delivery_worker_id=NULL, delivery_heartbeat_at=NULL, delivery_error=?, "
            "delivery_quarantined_at=?, delivery_quarantine_reason=?, updated_at=? "
            "WHERE id=? AND delivery_status='sending' AND delivery_worker_id=?",
            (reason[:4000], now, reason[:4000], now, job_id, worker_id),
        )
        if result.rowcount != 1:
            raise WorkerOwnershipError("Versandauftrag gehört diesem Worker nicht")


def has_quarantined_delivery_by_prefix(job_id_prefix: str, user_id: int) -> bool:
    _validate_user_id(user_id)
    if not isinstance(job_id_prefix, str):
        return False
    prefix = job_id_prefix.lower()
    if not 12 <= len(prefix) <= 32 or any(c not in "0123456789abcdef" for c in prefix):
        return False
    with _connect() as db:
        rows = db.execute(
            "SELECT id FROM jobs WHERE user_id=? AND status='completed' "
            "AND delivery_status='quarantined' AND id LIKE ? LIMIT 2",
            (user_id, prefix + "%"),
        ).fetchall()
    return len(rows) == 1


def retry_quarantined_delivery_by_prefix(
    job_id_prefix: str, user_id: int, confirmation: str,
) -> bool:
    """Retry an ambiguous send only after explicit duplicate-risk confirmation."""
    _validate_user_id(user_id)
    if confirmation != "DUPLICATE_RISK" or not isinstance(job_id_prefix, str):
        return False
    prefix = job_id_prefix.lower()
    if not 12 <= len(prefix) <= 32 or any(c not in "0123456789abcdef" for c in prefix):
        return False
    with transaction() as db:
        rows = db.execute(
            "SELECT id, output_path FROM jobs WHERE user_id=? AND status='completed' "
            "AND delivery_status='quarantined' AND output_path IS NOT NULL "
            "AND output_path != '' AND id LIKE ? LIMIT 2",
            (user_id, prefix + "%"),
        ).fetchall()
        if len(rows) != 1:
            return False
        output_path = Path(rows[0]["output_path"])
        try:
            if not stat.S_ISREG(output_path.lstat().st_mode):
                return False
        except OSError:
            return False
        now = time.time()
        result = db.execute(
            "UPDATE jobs SET delivery_status='pending', delivery_attempts=0, "
            "next_delivery_at=?, delivery_worker_id=NULL, delivery_heartbeat_at=NULL, "
            "delivery_error=NULL, delivery_quarantined_at=NULL, "
            "delivery_quarantine_reason=NULL, updated_at=? "
            "WHERE id=? AND user_id=? AND status='completed' "
            "AND delivery_status='quarantined'",
            (now, now, rows[0]["id"], user_id),
        )
        return result.rowcount == 1


def heartbeat_delivery(job_id, worker_id):
    """Aktualisiert den Heartbeat eines Versand-Workers."""
    _validate_job_id(job_id)
    _validate_worker_id(worker_id)
    with transaction() as db:
        # Timestamp only after acquiring SQLite's write lock. Capturing it
        # before BEGIN can make a lock-delayed heartbeat stale immediately.
        now = time.time()
        result = db.execute(
            "UPDATE jobs SET delivery_heartbeat_at=?, updated_at=? "
            "WHERE id=? AND delivery_status='sending' "
            "AND delivery_worker_id=?",
            (now, now, job_id, worker_id)
        )
        if result.rowcount != 1:
            raise WorkerOwnershipError(
                "Versandauftrag gehoert diesem Worker nicht"
            )


def recover_stale_deliveries(timeout_seconds: int = 120):
    """Markiert verwaiste Uploads als unklar statt sie blind erneut zu senden."""
    if type(timeout_seconds) is not int or timeout_seconds < 1:
        raise ValueError("Timeout muss eine positive ganze Zahl sein")
    with transaction() as db:
        # Compute the cutoff after lock acquisition so queued recovery cannot
        # act on a stale pre-lock snapshot of wall-clock time.
        now = time.time()
        cutoff = now - timeout_seconds
        result = db.execute(
            "UPDATE jobs SET delivery_status='quarantined', next_delivery_at=NULL, "
            "delivery_worker_id=NULL, delivery_heartbeat_at=NULL, delivery_error=?, "
            "delivery_quarantined_at=?, delivery_quarantine_reason=?, updated_at=? "
            "WHERE delivery_status='sending' "
            "AND (delivery_heartbeat_at IS NULL OR delivery_heartbeat_at <= ?)",
            (
                "Versandstatus nach Worker-Absturz unklar; manuelle Prüfung vor erneutem Senden erforderlich",
                now,
                "Verwaiste Versand-Lease; Telegram-Annahme ist unbekannt",
                now,
                cutoff,
            ),
        )
        return result.rowcount



def active_delivery_output_paths() -> set[str]:
    """Return output paths owned by active delivery leases."""
    with _connect() as connection:
        rows = connection.execute(
            "SELECT output_path FROM jobs "
            "WHERE delivery_status='sending' AND output_path IS NOT NULL"
        ).fetchall()
    return {str(Path(row["output_path"]).resolve()) for row in rows}


@contextmanager
def render_maintenance_guard():
    """Serialize render-artifact cleanup against every new render claim."""
    with transaction() as connection:
        active = connection.execute(
            "SELECT 1 FROM jobs WHERE status='processing' LIMIT 1"
        ).fetchone() is not None
        # Keep BEGIN IMMEDIATE open while the caller performs filesystem cleanup:
        # another worker cannot claim a render between this check and deletion.
        yield not active


def has_active_render_jobs() -> bool:
    """Return whether any render lease is active across all bot instances."""
    with _connect() as connection:
        return connection.execute(
            "SELECT 1 FROM jobs WHERE status='processing' LIMIT 1"
        ).fetchone() is not None


def active_input_paths() -> set[str]:
    """Return active inputs and prune expired staged-upload leases atomically."""
    with transaction() as connection:
        # Take the timestamp after BEGIN IMMEDIATE so a second bot instance
        # cannot retain expired rows indefinitely behind a stale read snapshot.
        now = time.time()
        connection.execute(
            "DELETE FROM staged_uploads WHERE expires_at <= ?", (now,)
        )
        rows = connection.execute(
            "SELECT input_path AS path FROM jobs "
            "WHERE status IN ('queued', 'processing') AND input_path != '' "
            "UNION SELECT path FROM staged_uploads WHERE expires_at > ?",
            (now,),
        ).fetchall()
    return {str(Path(row["path"]).resolve()) for row in rows}


def delivered_output_paths_older_than(retention_seconds: int = 7 * 24 * 60 * 60) -> set[str]:
    """Return output files safe to remove after successful delivery retention."""
    if type(retention_seconds) is not int or retention_seconds <= 0:
        raise ValueError("retention_seconds muss eine positive ganze Zahl sein")
    try:
        retention_value = float(retention_seconds)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("retention_seconds muss als endliche Zeitspanne darstellbar sein") from exc
    if not math.isfinite(retention_value):
        raise ValueError("retention_seconds muss als endliche Zeitspanne darstellbar sein")
    cutoff = time.time() - retention_value
    with _connect() as connection:
        rows = connection.execute(
            "SELECT output_path FROM jobs "
            "WHERE status = 'completed' AND delivery_status = 'sent' "
            "AND updated_at < ? AND output_path IS NOT NULL",
            (cutoff,),
        ).fetchall()
    return {str(Path(row["output_path"]).resolve()) for row in rows}
if __name__ == "__main__":
    initialize()
    print(f"DATABASE OK: {DB_PATH}")
