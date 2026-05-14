"""
database.py - Database layer for AI Attendance Tracking System
Supports SQLite (default) and MySQL.
"""

import sqlite3
import json
import logging
from datetime import date, datetime
from contextlib import contextmanager
from typing import Optional, List, Dict, Any

from config import (
    DATABASE_TYPE,
    SQLITE_DB_PATH,
    MYSQL_CONFIG,
)

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
#  Schema
# ──────────────────────────────────────────────────────────────────────────────

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS employees (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    emp_id      TEXT    UNIQUE NOT NULL,
    name        TEXT    NOT NULL,
    department  TEXT    DEFAULT 'General',
    image_path  TEXT    NOT NULL,
    embedding   TEXT,                          -- JSON-serialised float list
    created_at  TEXT    DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS attendance (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    emp_id      TEXT    NOT NULL,
    name        TEXT    NOT NULL,
    camera_id   TEXT    NOT NULL DEFAULT 'unknown',
    date        TEXT    NOT NULL,              -- YYYY-MM-DD
    time_in     TEXT    NOT NULL,              -- HH:MM:SS
    marked_at   TEXT    DEFAULT (datetime('now')),
    UNIQUE(emp_id, date)                       -- one record per day
);

CREATE TABLE IF NOT EXISTS unknown_faces (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    image_path  TEXT    NOT NULL,
    camera_id   TEXT    DEFAULT 'unknown',
    detected_at TEXT    DEFAULT (datetime('now'))
);
"""

MYSQL_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS employees (
    id          INT AUTO_INCREMENT PRIMARY KEY,
    emp_id      VARCHAR(64)  UNIQUE NOT NULL,
    name        VARCHAR(128) NOT NULL,
    department  VARCHAR(128) DEFAULT 'General',
    image_path  TEXT         NOT NULL,
    embedding   LONGTEXT,
    created_at  DATETIME     DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS attendance (
    id          INT AUTO_INCREMENT PRIMARY KEY,
    emp_id      VARCHAR(64)  NOT NULL,
    name        VARCHAR(128) NOT NULL,
    camera_id   VARCHAR(64)  NOT NULL DEFAULT 'unknown',
    date        DATE         NOT NULL,
    time_in     TIME         NOT NULL,
    marked_at   DATETIME     DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY uniq_emp_date (emp_id, date)
);

CREATE TABLE IF NOT EXISTS unknown_faces (
    id          INT AUTO_INCREMENT PRIMARY KEY,
    image_path  TEXT,
    camera_id   VARCHAR(64)  DEFAULT 'unknown',
    detected_at DATETIME     DEFAULT CURRENT_TIMESTAMP
);
"""


# ──────────────────────────────────────────────────────────────────────────────
#  Connection helpers
# ──────────────────────────────────────────────────────────────────────────────

@contextmanager
def _get_sqlite_conn():
    conn = sqlite3.connect(SQLITE_DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


@contextmanager
def _get_mysql_conn():
    try:
        import mysql.connector
    except ImportError:
        raise RuntimeError("mysql-connector-python not installed. Run: pip install mysql-connector-python")
    conn = mysql.connector.connect(**MYSQL_CONFIG)
    cursor = conn.cursor(dictionary=True)
    try:
        yield conn, cursor
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        cursor.close()
        conn.close()


def _execute(sql: str, params: tuple = (), fetch: str = "none") -> Any:
    """Unified execute for SQLite/MySQL."""
    if DATABASE_TYPE == "sqlite":
        with _get_sqlite_conn() as conn:
            cur = conn.execute(sql, params)
            if fetch == "one":
                row = cur.fetchone()
                return dict(row) if row else None
            elif fetch == "all":
                rows = cur.fetchall()
                return [dict(r) for r in rows]
            return cur.lastrowid
    else:
        # MySQL – swap ? placeholders for %s
        mysql_sql = sql.replace("?", "%s")
        with _get_mysql_conn() as (conn, cur):
            cur.execute(mysql_sql, params)
            if fetch == "one":
                return cur.fetchone()
            elif fetch == "all":
                return cur.fetchall()
            return cur.lastrowid


# ──────────────────────────────────────────────────────────────────────────────
#  Initialisation
# ──────────────────────────────────────────────────────────────────────────────

def init_db() -> None:
    """Create tables if they don't exist."""
    schema = SCHEMA_SQL if DATABASE_TYPE == "sqlite" else MYSQL_SCHEMA_SQL
    if DATABASE_TYPE == "sqlite":
        with _get_sqlite_conn() as conn:
            conn.executescript(schema)
    else:
        with _get_mysql_conn() as (conn, cur):
            for stmt in schema.strip().split(";"):
                stmt = stmt.strip()
                if stmt:
                    cur.execute(stmt)
    logger.info("Database initialised (%s)", DATABASE_TYPE)


# ──────────────────────────────────────────────────────────────────────────────
#  Employee CRUD
# ──────────────────────────────────────────────────────────────────────────────

def add_employee(emp_id: str, name: str, image_path: str,
                 department: str = "General",
                 embedding: Optional[List[float]] = None) -> int:
    embedding_json = json.dumps(embedding) if embedding else None
    row_id = _execute(
        "INSERT INTO employees (emp_id, name, department, image_path, embedding) "
        "VALUES (?, ?, ?, ?, ?)",
        (emp_id, name, department, image_path, embedding_json),
    )
    logger.info("Employee added: %s (%s)", name, emp_id)
    return row_id


def update_employee_embedding(emp_id: str, embedding: List[float]) -> None:
    _execute(
        "UPDATE employees SET embedding = ? WHERE emp_id = ?",
        (json.dumps(embedding), emp_id),
    )


def get_all_employees() -> List[Dict]:
    rows = _execute("SELECT * FROM employees", fetch="all")
    for row in rows:
        if row.get("embedding"):
            row["embedding"] = json.loads(row["embedding"])
    return rows


def get_employee_by_id(emp_id: str) -> Optional[Dict]:
    row = _execute("SELECT * FROM employees WHERE emp_id = ?", (emp_id,), fetch="one")
    if row and row.get("embedding"):
        row["embedding"] = json.loads(row["embedding"])
    return row


def employee_exists(emp_id: str) -> bool:
    row = _execute("SELECT id FROM employees WHERE emp_id = ?", (emp_id,), fetch="one")
    return row is not None


# ──────────────────────────────────────────────────────────────────────────────
#  Attendance
# ──────────────────────────────────────────────────────────────────────────────

def mark_attendance(emp_id: str, name: str, camera_id: str = "unknown") -> bool:
    """
    Mark attendance for today. Returns True if newly marked, False if already done.
    Raises on DB errors.
    """
    today = date.today().isoformat()
    now = datetime.now().strftime("%H:%M:%S")

    # Check if already marked
    existing = _execute(
        "SELECT id FROM attendance WHERE emp_id = ? AND date = ?",
        (emp_id, today),
        fetch="one",
    )
    if existing:
        return False  # already marked today

    _execute(
        "INSERT INTO attendance (emp_id, name, camera_id, date, time_in) VALUES (?, ?, ?, ?, ?)",
        (emp_id, name, camera_id, today, now),
    )
    return True


def get_attendance_today() -> List[Dict]:
    today = date.today().isoformat()
    return _execute(
        "SELECT a.*, e.department FROM attendance a "
        "LEFT JOIN employees e ON a.emp_id = e.emp_id "
        "WHERE a.date = ? ORDER BY a.time_in",
        (today,),
        fetch="all",
    )


def get_attendance_by_date(target_date: str) -> List[Dict]:
    return _execute(
        "SELECT a.*, e.department FROM attendance a "
        "LEFT JOIN employees e ON a.emp_id = e.emp_id "
        "WHERE a.date = ? ORDER BY a.time_in",
        (target_date,),
        fetch="all",
    )


def get_attendance_stats_today() -> Dict:
    today = date.today().isoformat()
    present = _execute(
        "SELECT COUNT(*) as cnt FROM attendance WHERE date = ?", (today,), fetch="one"
    )
    total = _execute("SELECT COUNT(*) as cnt FROM employees", fetch="one")
    return {
        "date": today,
        "present": present["cnt"] if present else 0,
        "total_employees": total["cnt"] if total else 0,
    }


# ──────────────────────────────────────────────────────────────────────────────
#  Unknown faces
# ──────────────────────────────────────────────────────────────────────────────

def log_unknown_face(image_path: str, camera_id: str = "unknown") -> None:
    _execute(
        "INSERT INTO unknown_faces (image_path, camera_id) VALUES (?, ?)",
        (image_path, camera_id),
    )
