"""SQLite database: schema, connection handling and default-admin seeding."""
import os
import sqlite3
from datetime import datetime, timezone

from flask import current_app, g
from werkzeug.security import generate_password_hash

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    name          TEXT NOT NULL,
    email         TEXT UNIQUE,
    username      TEXT UNIQUE,
    password_hash TEXT NOT NULL,
    role          TEXT NOT NULL DEFAULT 'user'    CHECK (role IN ('user', 'admin')),
    status        TEXT NOT NULL DEFAULT 'PENDING' CHECK (status IN ('PENDING', 'APPROVED', 'REJECTED')),
    created_at    TEXT NOT NULL,
    reviewed_at   TEXT,
    last_login    TEXT
);
CREATE TABLE IF NOT EXISTS predictions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id       INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    source        TEXT NOT NULL,
    true_label    TEXT,
    predicted     TEXT NOT NULL,
    confidence    REAL NOT NULL,
    probabilities TEXT NOT NULL,
    erp           TEXT,
    created_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS activity_logs (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    INTEGER REFERENCES users(id) ON DELETE SET NULL,
    actor      TEXT NOT NULL,
    action     TEXT NOT NULL,
    details    TEXT,
    ip         TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_pred_user ON predictions(user_id);
CREATE INDEX IF NOT EXISTS idx_act_user ON activity_logs(user_id);
"""

DEFAULT_ADMIN = ("admin", "Admin@123")


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(current_app.config["DATABASE"])
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys = ON")
    return g.db


def close_db(_exc=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db(path):
    """Create tables and the default admin account (only if no admin exists)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    if not con.execute("SELECT 1 FROM users WHERE role='admin'").fetchone():
        user, pwd = DEFAULT_ADMIN
        con.execute("INSERT INTO users (name, username, password_hash, role, status, created_at) "
                    "VALUES (?, ?, ?, 'admin', 'APPROVED', ?)",
                    ("Administrator", user, generate_password_hash(pwd), now()))
    con.commit()
    con.close()


def log_activity(user_id, actor, action, details=None, ip=None):
    db = get_db()
    db.execute("INSERT INTO activity_logs (user_id, actor, action, details, ip, created_at) VALUES (?,?,?,?,?,?)",
               (user_id, actor, action, details, ip, now()))
    db.commit()
