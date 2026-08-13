from __future__ import annotations

import os
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker, Session
from database.models import Base

DB_PATH = os.getenv("SQLITE_DB_PATH", "blog_platform.db")
DATABASE_URL = f"sqlite:///{DB_PATH}"

engine = create_engine(
    DATABASE_URL,
    connect_args={
        "check_same_thread": False,
        "timeout": 60,  # Wait up to 60 seconds for lock release
    },
    echo=False,
)

# Enable WAL (Write-Ahead Logging) mode & busy_timeout safely for concurrent read/write support
@event.listens_for(engine, "connect")
def set_sqlite_pragma(dbapi_connection, connection_record):
    try:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA busy_timeout = 60000")
        try:
            cursor.execute("PRAGMA journal_mode=WAL")
        except Exception:
            pass
        cursor.close()
    except Exception:
        pass

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def init_db():
    """Create database tables safely if they do not exist and migrate missing columns."""
    try:
        Base.metadata.create_all(bind=engine)
        with engine.connect() as conn:
            try:
                conn.execute(text("ALTER TABLE documents ADD COLUMN user_id VARCHAR(36) REFERENCES users(id)"))
                conn.commit()
            except Exception:
                pass
            try:
                conn.execute(text("ALTER TABLE documents ADD COLUMN conversation_id VARCHAR(36) REFERENCES conversations(id)"))
                conn.commit()
            except Exception:
                pass
            try:
                conn.execute(text("ALTER TABLE blogs ADD COLUMN title VARCHAR(255)"))
                conn.commit()
            except Exception:
                pass
            try:
                conn.execute(text("ALTER TABLE blogs ADD COLUMN updated_at DATETIME"))
                conn.commit()
            except Exception:
                pass
    except Exception:
        pass

def get_db_session() -> Session:
    """Get a fresh database session context."""
    return SessionLocal()
