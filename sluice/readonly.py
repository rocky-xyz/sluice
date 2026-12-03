"""Opening a SQLite store so that nothing can be written through it (docs/specs/17)."""

import sqlite3
from pathlib import Path


def open_read_only(path: Path, schema_version: int) -> sqlite3.Connection:
    """A connection to an existing store that SQLite itself keeps from writing.

    Nothing is created when the file is missing, and a store of another schema
    version is refused rather than migrated.
    """
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist")
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False)
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version != schema_version:
        conn.close()
        raise RuntimeError(f"{path} has schema version {version}, expected {schema_version}")
    return conn
