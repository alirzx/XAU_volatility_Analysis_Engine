import sqlite3
from pathlib import Path

from src.api.config import settings


MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"


def connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = Path(db_path or settings.prediction_db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def initialize_database(db_path: Path | None = None) -> None:
    with connect(db_path) as conn:
        for migration in sorted(MIGRATIONS_DIR.glob("*.sql")):
            conn.executescript(migration.read_text(encoding="utf-8"))
        conn.commit()
