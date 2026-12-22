"""SQLite storage for camera-relative object observations."""
import json
import sqlite3
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "database" / "object_memory.db"


def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=15)
    connection.execute("PRAGMA journal_mode=WAL")
    return connection


def create_database():
    with _connect() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS object_memory (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                object_name TEXT NOT NULL,
                position TEXT,
                confidence REAL,
                observed_at TEXT NOT NULL,
                horizontal_position TEXT,
                vertical_position TEXT,
                apparent_size TEXT,
                nearby_objects TEXT,
                possible_surface TEXT
            )
        """)
        con.execute("CREATE INDEX IF NOT EXISTS idx_object_memory_name_time ON object_memory(object_name, observed_at)")
    print("Object Memory database is ready.")


def save_object(object_name, position, confidence=0.0, horizontal_position=None,
                vertical_position=None, apparent_size=None, nearby_objects=None,
                possible_surface=None):
    create_database()
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    nearby_json = json.dumps(nearby_objects or [], ensure_ascii=False)
    with _connect() as con:
        con.execute("""
            INSERT INTO object_memory
            (object_name, position, confidence, observed_at, horizontal_position,
             vertical_position, apparent_size, nearby_objects, possible_surface)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (object_name, position, float(confidence or 0), timestamp,
              horizontal_position, vertical_position, apparent_size,
              nearby_json, possible_surface))


def _get_object(name, offset=0):
    create_database()
    with _connect() as con:
        row = con.execute("""
            SELECT object_name, position, confidence, observed_at,
                   horizontal_position, vertical_position, apparent_size,
                   nearby_objects, possible_surface
            FROM object_memory
            WHERE lower(object_name) = lower(?)
            ORDER BY id DESC LIMIT 1 OFFSET ?
        """, (name.strip(), offset)).fetchone()
    return row


def get_latest_object(name):
    return _get_object(name, 0)


def get_previous_object(name):
    return _get_object(name, 1)
