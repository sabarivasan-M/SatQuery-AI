"""Apply additive SQLite schema upgrades for existing SatQuery workspaces."""
from sqlalchemy import Engine

from app.db.base import Base
from app.db.models import ModelExecution, OutputArtifact, RasterAsset, UploadedRegion

PERSISTENCE_TABLES = [
    UploadedRegion.__table__, RasterAsset.__table__, ModelExecution.__table__, OutputArtifact.__table__,
]
SCHEMA_VERSION = 1


def migrate_database(engine: Engine) -> None:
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
