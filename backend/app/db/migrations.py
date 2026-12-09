"""Apply additive database schema upgrades for SQLite and PostgreSQL+PostGIS workspaces."""
from sqlalchemy import Engine, text

from app.db.base import Base
from app.db.models import (
    BenchmarkRun,
    InferenceJob,
    MissionOwnership,
    ModelExecution,
    OutputArtifact,
    RasterAsset,
    UploadedRegion,
    User,
)

PERSISTENCE_TABLES = [
    UploadedRegion.__table__, RasterAsset.__table__, ModelExecution.__table__, OutputArtifact.__table__,
]
OPTIONAL_TABLES = [BenchmarkRun.__table__, User.__table__, MissionOwnership.__table__, InferenceJob.__table__]
SCHEMA_VERSION = 1


def _migrate_sqlite(engine: Engine) -> None:
    with engine.begin() as connection:
        connection.exec_driver_sql("BEGIN IMMEDIATE")
        version = connection.exec_driver_sql("PRAGMA user_version").scalar_one()
        if version > SCHEMA_VERSION:
            raise RuntimeError(f"Unsupported SatQuery database schema version {version}.")
        if version == 0:
            legacy_tables = [table for table in Base.metadata.sorted_tables if table not in PERSISTENCE_TABLES]
            Base.metadata.create_all(connection, tables=legacy_tables)
            Base.metadata.create_all(connection, tables=PERSISTENCE_TABLES)
            connection.exec_driver_sql("PRAGMA user_version = 1")
        Base.metadata.create_all(connection, tables=OPTIONAL_TABLES, checkfirst=True)


def _migrate_postgres(engine: Engine) -> None:
    with engine.begin() as connection:
        connection.execute(text(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            "version INTEGER PRIMARY KEY, "
            "applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()"
            ")"
        ))
        version = connection.execute(text("SELECT COALESCE(MAX(version), 0) FROM schema_migrations")).scalar_one()
        if version > SCHEMA_VERSION:
            raise RuntimeError(f"Unsupported SatQuery database schema version {version}.")
        if version == 0:
            Base.metadata.create_all(connection)
            connection.execute(text("INSERT INTO schema_migrations (version) VALUES (:v)"), {"v": SCHEMA_VERSION})


def migrate_database(engine: Engine) -> None:
    if engine.dialect.name == "sqlite":
        _migrate_sqlite(engine)
    elif engine.dialect.name == "postgresql":
        _migrate_postgres(engine)
    else:
        Base.metadata.create_all(engine)
