from sqlalchemy.orm import Session

from app.db.models import UploadedRegion
from app.demo_data.scenarios import REGIONS


def get_region(db: Session, key: str) -> dict | None:
    if key in REGIONS:
        return REGIONS[key]
    region = db.get(UploadedRegion, key)
    if region is None:
        return None
    return {
        "label": region.label,
        "description": region.description,
        "bbox": region.bbox,
        "modes": region.modes,
        "metadata_source": region.metadata_source,
    }
