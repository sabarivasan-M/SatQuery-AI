"""Audit log helper for recording mission, raster, and inference lifecycle events."""
from __future__ import annotations

from sqlalchemy.orm import Session

from app.db.models import AuditLogEntry


def record_audit(
    db: Session,
    action: str,
    *,
    mission_id: str | None = None,
    actor: str = "system",
    details: str = "",
) -> AuditLogEntry:
    entry = AuditLogEntry(
        mission_id=mission_id,
        action=action,
        actor=actor,
        details=details,
    )
    db.add(entry)
    return entry
