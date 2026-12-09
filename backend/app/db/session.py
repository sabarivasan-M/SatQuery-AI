import os
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

DB_PATH = Path(__file__).resolve().parents[2] / "satquery.db"
ENGINE_URL = os.environ.get("SATQUERY_DATABASE_URL") or os.environ.get("DATABASE_URL") or f"sqlite:///{DB_PATH}"

connect_args = {"check_same_thread": False} if ENGINE_URL.startswith("sqlite") else {}
engine = create_engine(ENGINE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def get_db():
    db: Session = SessionLocal()
    try:
        yield db
    finally:
        db.close()
