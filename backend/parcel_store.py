"""SQLite-default persistence for the parcel photo library & auth, with optional MySQL via DATABASE_URL."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
SQLITE_DB = ROOT / "instance" / "cvbox.sqlite3"


class StoreUnavailable(RuntimeError):
    """The parcel library cannot currently reach its configured database."""


_SQLITE_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS qc_users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT NOT NULL UNIQUE,
        password_hash TEXT NOT NULL,
        role TEXT NOT NULL CHECK (role IN ('admin','inspector','viewer'))
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS qc_sessions (
        token_hash TEXT PRIMARY KEY,
        user_id INTEGER NOT NULL,
        expires_at TEXT NOT NULL,
        FOREIGN KEY (user_id) REFERENCES qc_users(id) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_qc_sessions_exp ON qc_sessions(expires_at)",
    """
    CREATE TABLE IF NOT EXISTS parcel_photos (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        jpeg BLOB NOT NULL,
        width INTEGER NOT NULL,
        height INTEGER NOT NULL,
        created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%f', 'now'))
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS parcel_photo_sources (
        parcel_id INTEGER PRIMARY KEY,
        dataset TEXT NOT NULL,
        source_key TEXT NOT NULL,
        original_split TEXT,
        source_url TEXT NOT NULL,
        original_sha256 TEXT NOT NULL,
        UNIQUE (dataset, source_key),
        FOREIGN KEY (parcel_id) REFERENCES parcel_photos(id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS parcel_photo_usage (
        parcel_id INTEGER PRIMARY KEY,
        usage_code TEXT NOT NULL,
        FOREIGN KEY (parcel_id) REFERENCES parcel_photos(id) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_parcel_usage ON parcel_photo_usage(usage_code)",
    """
    CREATE TABLE IF NOT EXISTS parcel_batches (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        engine TEXT NOT NULL,
        total INTEGER NOT NULL,
        verified INTEGER NOT NULL,
        failed INTEGER NOT NULL,
        created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%f', 'now'))
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS parcel_batch_items (
        batch_id INTEGER NOT NULL,
        position INTEGER NOT NULL,
        parcel_id INTEGER NOT NULL,
        name TEXT NOT NULL,
        status TEXT NOT NULL,
        result TEXT,
        error TEXT,
        PRIMARY KEY (batch_id, position),
        UNIQUE (batch_id, parcel_id),
        FOREIGN KEY (batch_id) REFERENCES parcel_batches(id) ON DELETE CASCADE,
        FOREIGN KEY (parcel_id) REFERENCES parcel_photos(id)
    )
    """,
)

_MYSQL_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS parcel_photos (
        id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
        name VARCHAR(255) NOT NULL,
        jpeg MEDIUMBLOB NOT NULL,
        width INT UNSIGNED NOT NULL,
        height INT UNSIGNED NOT NULL,
        created_at TIMESTAMP(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    """
    CREATE TABLE IF NOT EXISTS parcel_photo_sources (
        parcel_id BIGINT UNSIGNED PRIMARY KEY,
        dataset VARCHAR(80) NOT NULL,
        source_key VARCHAR(400) NOT NULL,
        original_split VARCHAR(30),
        source_url VARCHAR(500) NOT NULL,
        original_sha256 CHAR(64) NOT NULL,
        UNIQUE KEY uq_parcel_source (dataset, source_key),
        FOREIGN KEY (parcel_id) REFERENCES parcel_photos(id) ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    """
    CREATE TABLE IF NOT EXISTS parcel_photo_usage (
        parcel_id BIGINT UNSIGNED PRIMARY KEY,
        usage_code ENUM('train','validation','pilot_test','external','personal_test','other') NOT NULL,
        INDEX (usage_code),
        FOREIGN KEY (parcel_id) REFERENCES parcel_photos(id) ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    """
    CREATE TABLE IF NOT EXISTS parcel_batches (
        id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
        engine VARCHAR(64) NOT NULL,
        total INT UNSIGNED NOT NULL,
        verified INT UNSIGNED NOT NULL,
        failed INT UNSIGNED NOT NULL,
        created_at TIMESTAMP(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    """
    CREATE TABLE IF NOT EXISTS parcel_batch_items (
        batch_id BIGINT UNSIGNED NOT NULL,
        position INT UNSIGNED NOT NULL,
        parcel_id BIGINT UNSIGNED NOT NULL,
        name VARCHAR(255) NOT NULL,
        status ENUM('verified', 'error') NOT NULL,
        result JSON,
        error TEXT,
        PRIMARY KEY (batch_id, position),
        UNIQUE KEY uq_batch_parcel (batch_id, parcel_id),
        FOREIGN KEY (batch_id) REFERENCES parcel_batches(id) ON DELETE CASCADE,
        FOREIGN KEY (parcel_id) REFERENCES parcel_photos(id)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
)

_SCHEMA_LOCK = Lock()
_READY_TARGETS: set[tuple] = set()
_PHOTO_METADATA = "id, name, width, height, created_at"
_BATCH_METADATA = "id, engine, total, verified, failed, created_at"


def storage_backend() -> str:
    url = os.environ.get("DATABASE_URL", "").strip()
    if url.lower().startswith(("mysql://", "mysql+pymysql://")):
        return "mysql"
    return "sqlite"


def _sqlite_path() -> Path:
    url = os.environ.get("DATABASE_URL", "").strip()
    if url.lower().startswith("sqlite:///"):
        raw = url[len("sqlite:///"):]
        return Path(raw) if Path(raw).is_absolute() else (ROOT / raw)
    return SQLITE_DB


def _mysql_options() -> dict:
    url = os.environ.get("DATABASE_URL", "").strip()
    if not url.lower().startswith(("mysql://", "mysql+pymysql://")):
        raise StoreUnavailable("DATABASE_URL is not configured for MySQL.")
    parsed = urlparse(url.replace("mysql+pymysql://", "mysql://", 1))
    return dict(
        host=parsed.hostname or "127.0.0.1",
        port=parsed.port or 3306,
        user=parsed.username or "",
        password=parsed.password or "",
        database=(parsed.path or "").lstrip("/"),
    )


def _translate_sql_to_sqlite(sql: str, params: tuple | list | None) -> tuple[str, tuple]:
    """Translate lightweight MySQL-flavored queries in access/parcel_store to SQLite."""
    q = sql
    args = list(params or ())

    # Replace DATE_ADD(UTC_TIMESTAMP(), INTERVAL %s SECOND) with computed ISO UTC timestamp
    if "DATE_ADD(UTC_TIMESTAMP(), INTERVAL %s SECOND)" in q:
        # Locate which %s corresponds to the interval
        prefix = q.split("DATE_ADD(UTC_TIMESTAMP(), INTERVAL %s SECOND)", 1)[0]
        idx = prefix.count("%s")
        seconds = int(args[idx])
        args[idx] = (datetime.now(timezone.utc) + timedelta(seconds=seconds)).strftime("%Y-%m-%d %H:%M:%S")
        q = q.replace("DATE_ADD(UTC_TIMESTAMP(), INTERVAL %s SECOND)", "?")

    q = q.replace("UTC_TIMESTAMP()", "strftime('%Y-%m-%d %H:%M:%S', 'now')")
    q = re.sub(r"\bINSERT\s+IGNORE\s+INTO\b", "INSERT OR IGNORE INTO", q, flags=re.I)
    q = re.sub(r"\bFOR\s+UPDATE\b", "", q, flags=re.I)
    q = re.sub(r"CAST\((.+?)\s+AS\s+UNSIGNED\)", r"CAST(\1 AS INTEGER)", q, flags=re.I)
    q = re.sub(
        r"ON\s+DUPLICATE\s+KEY\s+UPDATE\s+usage_code\s*=\s*%s",
        "ON CONFLICT(parcel_id) DO UPDATE SET usage_code = excluded.usage_code",
        q,
        flags=re.I,
    )
    # Trim trailing param if ON DUPLICATE KEY UPDATE was replaced
    if "ON CONFLICT(parcel_id)" in q and q.count("%s") < len(args):
        args = args[: q.count("%s")]

    q = q.replace("%s", "?")
    # Normalize datetime objects to ISO strings
    norm_args = tuple(
        v.strftime("%Y-%m-%d %H:%M:%S") if isinstance(v, datetime) else v
        for v in args
    )
    return q, norm_args


class _SQLiteDictCursor:
    def __init__(self, conn: sqlite3.Connection):
        self._cur = conn.cursor()

    @property
    def lastrowid(self):
        return self._cur.lastrowid

    @property
    def rowcount(self):
        return self._cur.rowcount

    def execute(self, sql: str, params=None):
        q, args = _translate_sql_to_sqlite(sql, params)
        self._cur.execute(q, args)
        return self

    def executemany(self, sql: str, seq_of_params):
        for p in seq_of_params:
            self.execute(sql, p)
        return self

    def fetchone(self):
        row = self._cur.fetchone()
        return dict(row) if row is not None else None

    def fetchall(self):
        return [dict(row) for row in self._cur.fetchall()]


@contextmanager
def _transaction():
    if storage_backend() == "mysql":
        import pymysql
        from pymysql.cursors import DictCursor

        options = _mysql_options()
        identity = ("mysql", options["host"], options["port"], options["database"], options["user"])
        connection = None
        try:
            connection = pymysql.connect(
                **options,
                charset="utf8mb4",
                cursorclass=DictCursor,
                connect_timeout=5,
                read_timeout=15,
                write_timeout=15,
                init_command="SET time_zone = '+00:00'",
                autocommit=False,
            )
            with connection.cursor() as cursor:
                with _SCHEMA_LOCK:
                    if identity not in _READY_TARGETS:
                        for statement in _MYSQL_SCHEMA:
                            cursor.execute(statement)
                        _READY_TARGETS.add(identity)
                yield cursor
            connection.commit()
        except pymysql.MySQLError as error:
            raise StoreUnavailable("MySQL could not complete the parcel library operation.") from error
        finally:
            if connection is not None:
                connection.close()
        return

    db_path = _sqlite_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    identity = ("sqlite", str(db_path.resolve()))
    conn = sqlite3.connect(db_path, timeout=15)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        with _SCHEMA_LOCK:
            if identity not in _READY_TARGETS:
                for stmt in _SQLITE_SCHEMA:
                    conn.execute(stmt)
                conn.commit()
                _READY_TARGETS.add(identity)
        cursor = _SQLiteDictCursor(conn)
        yield cursor
        conn.commit()
    except sqlite3.Error as error:
        conn.rollback()
        raise StoreUnavailable(f"SQLite error: {error}") from error
    finally:
        conn.close()


def initialize():
    """Ensure SQLite/MySQL tables exist."""
    with _transaction():
        pass


def add_parcels(images, *, source=None):
    with _transaction() as cursor:
        created = []
        for image in images:
            cursor.execute(
                "INSERT INTO parcel_photos (name, jpeg, width, height) VALUES (%s, %s, %s, %s)",
                (image["name"], image["jpeg"], image["width"], image["height"]),
            )
            parcel_id = cursor.lastrowid
            if source:
                cursor.execute(
                    """INSERT INTO parcel_photo_sources
                    (parcel_id,dataset,source_key,source_url,original_sha256) VALUES (%s,%s,%s,%s,%s)""",
                    (parcel_id, source, f"upload-{parcel_id}", "", image["sha256"]),
                )
            cursor.execute(f"SELECT {_PHOTO_METADATA} FROM parcel_photos WHERE id = %s", (parcel_id,))
            created.append(cursor.fetchone())
        return created


def personal_test_hashes(hashes):
    if not hashes:
        return set()
    placeholders = ", ".join(["%s"] * len(hashes))
    with _transaction() as cursor:
        cursor.execute(
            f"""SELECT s.original_sha256 FROM parcel_photo_sources s
            LEFT JOIN parcel_photo_usage u ON u.parcel_id=s.parcel_id
            WHERE (s.dataset=%s OR u.usage_code='personal_test') AND s.original_sha256 IN ({placeholders})""",
            ("自建测试集", *hashes),
        )
        return {row["original_sha256"] for row in cursor.fetchall()}


_PHOTO_GROUPS = """FROM parcel_photos p
    LEFT JOIN parcel_photo_sources s ON s.parcel_id=p.id
    LEFT JOIN parcel_photo_usage u ON u.parcel_id=p.id"""
_GROUPED_PHOTO_METADATA = """p.id,p.name,p.width,p.height,p.created_at,
    s.dataset,s.source_key,s.original_split,s.source_url,s.original_sha256,
    COALESCE(u.usage_code,'other') AS project_usage"""


def group_filter(dataset, usage):
    clauses = []
    params = []
    if dataset == "_upload":
        clauses.append("s.dataset IS NULL")
    elif dataset:
        clauses.append("s.dataset=%s")
        params.append(dataset)
    if usage:
        clauses.append("COALESCE(u.usage_code,'other')=%s")
        params.append(usage)
    return (" WHERE " + " AND ".join(clauses) if clauses else ""), tuple(params)


def list_parcels(limit=100, offset=0, *, dataset=None, usage=None):
    where, params = group_filter(dataset, usage)
    with _transaction() as cursor:
        cursor.execute(f"SELECT COUNT(*) AS total {_PHOTO_GROUPS}{where}", params)
        total = cursor.fetchone()["total"]
        cursor.execute(
            f"""SELECT {_GROUPED_PHOTO_METADATA} {_PHOTO_GROUPS}{where}
            ORDER BY p.id DESC LIMIT %s OFFSET %s""",
            (*params, limit, offset),
        )
        return cursor.fetchall(), total


def import_parcels(images):
    with _transaction() as cursor:
        added = linked = 0
        for item in images:
            cursor.execute(
                "SELECT parcel_id,original_sha256 FROM parcel_photo_sources WHERE dataset=%s AND source_key=%s FOR UPDATE",
                (item["dataset"], item["source_key"]),
            )
            existing = cursor.fetchone()
            if existing:
                if existing["original_sha256"] != item["sha256"]:
                    raise ValueError(f"Source photo changed: {item['source_key']}")
                parcel_id = existing["parcel_id"]
            else:
                parcel_id = None
                if item.get("link_sample"):
                    cursor.execute(
                        """SELECT p.id,p.jpeg FROM parcel_photos p
                        LEFT JOIN parcel_photo_sources s ON s.parcel_id=p.id
                        WHERE p.name=%s AND s.parcel_id IS NULL ORDER BY p.id""",
                        (item["name"],),
                    )
                    parcel_id = next((r["id"] for r in cursor.fetchall() if r["jpeg"] == item["jpeg"]), None)
                if parcel_id is None:
                    cursor.execute(
                        "INSERT INTO parcel_photos (name,jpeg,width,height) VALUES (%s,%s,%s,%s)",
                        (item["name"], item["jpeg"], item["width"], item["height"]),
                    )
                    parcel_id = cursor.lastrowid
                    added += 1
                else:
                    linked += 1
                cursor.execute(
                    """INSERT INTO parcel_photo_sources
                    (parcel_id,dataset,source_key,original_split,source_url,original_sha256)
                    VALUES (%s,%s,%s,%s,%s,%s)""",
                    (parcel_id, item["dataset"], item["source_key"], item["split"], item["url"], item["sha256"]),
                )
            if use := item.get("usage_code"):
                cursor.execute(
                    """INSERT INTO parcel_photo_usage (parcel_id,usage_code) VALUES (%s,%s)
                       ON DUPLICATE KEY UPDATE usage_code=%s""",
                    (parcel_id, use, use),
                )
        return added, linked


def evaluation_source_hashes():
    with _transaction() as cursor:
        cursor.execute(
            """SELECT s.original_sha256 FROM parcel_photo_sources s
            JOIN parcel_photo_usage u ON u.parcel_id=s.parcel_id
            WHERE u.usage_code IN ('train','validation','pilot_test','external')"""
        )
        return {row["original_sha256"] for row in cursor.fetchall()}


def set_photo_usages(records):
    with _transaction() as cursor:
        cursor.executemany(
            """INSERT INTO parcel_photo_usage (parcel_id,usage_code)
            SELECT parcel_id,%s FROM parcel_photo_sources WHERE dataset=%s AND source_key=%s
            ON DUPLICATE KEY UPDATE usage_code=%s""",
            [(usage, dataset, key, usage) for dataset, key, usage in records],
        )


def parcel_groups():
    with _transaction() as cursor:
        cursor.execute(
            """SELECT COALESCE(s.dataset,'_upload') AS dataset, COUNT(*) AS total
            FROM parcel_photos p LEFT JOIN parcel_photo_sources s ON s.parcel_id=p.id
            GROUP BY COALESCE(s.dataset,'_upload') ORDER BY dataset"""
        )
        return cursor.fetchall()


def parcel_ids(*, dataset=None, usage=None):
    where, params = group_filter(dataset, usage)
    with _transaction() as cursor:
        cursor.execute(f"SELECT p.id {_PHOTO_GROUPS}{where} ORDER BY p.id", params)
        return [row["id"] for row in cursor.fetchall()]


def get_parcel_image(parcel_id):
    with _transaction() as cursor:
        cursor.execute("SELECT jpeg FROM parcel_photos WHERE id = %s", (parcel_id,))
        row = cursor.fetchone()
        return row["jpeg"] if row else None


def get_personal_photo_preview(digest):
    with _transaction() as cursor:
        cursor.execute(
            """SELECT p.jpeg FROM parcel_photos p
            JOIN parcel_photo_sources s ON s.parcel_id=p.id
            JOIN parcel_photo_usage u ON u.parcel_id=p.id
            WHERE s.original_sha256=%s AND u.usage_code='personal_test' LIMIT 1""",
            (digest,),
        )
        row = cursor.fetchone()
        return row["jpeg"] if row else None


def get_parcel_metadata(parcel_id):
    with _transaction() as cursor:
        cursor.execute(f"SELECT {_GROUPED_PHOTO_METADATA} {_PHOTO_GROUPS} WHERE p.id=%s", (parcel_id,))
        return cursor.fetchone()


def latest_predictions(ids):
    if not ids:
        return {}
    placeholders = ", ".join(["%s"] * len(ids))
    with _transaction() as cursor:
        cursor.execute(
            f"""SELECT item.parcel_id,item.result FROM parcel_batch_items item
            JOIN (SELECT parcel_id, MAX(batch_id) AS batch_id FROM parcel_batch_items
                  WHERE status='verified' AND result IS NOT NULL AND parcel_id IN ({placeholders})
                  GROUP BY parcel_id) latest
            ON item.parcel_id=latest.parcel_id AND item.batch_id=latest.batch_id""",
            tuple(ids),
        )
        return {row["parcel_id"]: json.loads(row["result"]) for row in cursor.fetchall()}


def select_parcels(ids=None, limit=100):
    if ids is not None and not ids:
        return []
    with _transaction() as cursor:
        if ids is None:
            cursor.execute("SELECT id, name, jpeg FROM parcel_photos ORDER BY id LIMIT %s", (limit,))
            return cursor.fetchall()
        placeholders = ", ".join(["%s"] * len(ids))
        cursor.execute(f"SELECT id, name, jpeg FROM parcel_photos WHERE id IN ({placeholders})", tuple(ids))
        by_id = {row["id"]: row for row in cursor.fetchall()}
        return [by_id[parcel_id] for parcel_id in ids if parcel_id in by_id]


def save_batch(entries, *, engine="onnx"):
    total = len(entries)
    verified = sum(entry["status"] == "verified" for entry in entries)
    with _transaction() as cursor:
        cursor.execute(
            "INSERT INTO parcel_batches (engine, total, verified, failed) VALUES (%s, %s, %s, %s)",
            (engine, total, verified, total - verified),
        )
        batch_id = cursor.lastrowid
        cursor.executemany(
            """
            INSERT INTO parcel_batch_items
                (batch_id, position, parcel_id, name, status, result, error)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            [
                (
                    batch_id,
                    index,
                    entry["parcel_id"],
                    entry["name"],
                    entry["status"],
                    json.dumps(entry["result"], ensure_ascii=False, allow_nan=False)
                    if entry["result"] is not None
                    else None,
                    entry["error"],
                )
                for index, entry in enumerate(entries)
            ],
        )
        return batch_id


def get_batch(batch_id):
    with _transaction() as cursor:
        cursor.execute(f"SELECT {_BATCH_METADATA} FROM parcel_batches WHERE id = %s", (batch_id,))
        batch = cursor.fetchone()
        if batch is None:
            return None
        cursor.execute(
            """
            SELECT parcel_id, name, status, result, error FROM parcel_batch_items
            WHERE batch_id = %s ORDER BY position
            """,
            (batch_id,),
        )
        items = cursor.fetchall()
        for entry in items:
            if entry["result"] is not None:
                entry["result"] = json.loads(entry["result"])
        return dict(batch, items=items)


def list_batches(limit=100, offset=0):
    with _transaction() as cursor:
        cursor.execute("SELECT COUNT(*) AS total FROM parcel_batches")
        total = cursor.fetchone()["total"]
        cursor.execute(
            f"SELECT {_BATCH_METADATA} FROM parcel_batches ORDER BY id DESC LIMIT %s OFFSET %s",
            (limit, offset),
        )
        return cursor.fetchall(), total


def statistics_predictions(since, until):
    with _transaction() as cursor:
        cursor.execute(
            """
            SELECT b.created_at, i.parcel_id, i.result, s.original_sha256, u.usage_code
            FROM parcel_batches b JOIN parcel_batch_items i ON i.batch_id = b.id
            LEFT JOIN parcel_photo_sources s ON s.parcel_id = i.parcel_id
            LEFT JOIN parcel_photo_usage u ON u.parcel_id = i.parcel_id
            WHERE b.created_at >= %s AND b.created_at < %s AND i.status = 'verified' AND i.result IS NOT NULL
            """,
            (since, until),
        )
        return cursor.fetchall()
