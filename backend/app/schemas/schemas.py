from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict


class ObservationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    region_key: str
    name: str
    sensor_type: str
    modality: str
    role: str
    acquisition_time: datetime
    crs: str
    resolution_m: float
    bands: list
    footprint_geometry: dict
    preprocessing: str
    image_path: str
    width: int
    height: int


class EvidenceOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    mission_id: str
    type: str
    source_service: str
    title: str
    description: str
    geometry: dict | None
    metrics: dict | None
    supporting_observation_ids: list
    validation_status: str
    strength: float


class ExecutionStepOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    step_index: int
    stage: str
    service_name: str
    status: str
    input_summary: str
    output_summary: str
    warnings: list
    started_at: datetime | None
    completed_at: datetime | None


class ModelExecutionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    step_id: str
    implementation: str
    inference_kind: str
    version: str | None
    checkpoint: str | None
    parameters: dict | None


class RasterAssetOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    role: str
    original_name: str
    sha256: str
    preview_path: str | None
    raster_metadata: dict
    acquisition_time: datetime | None
    sensor_metadata: dict


class OutputArtifactOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    execution_step_id: str
    kind: str


class AuditLogOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    mission_id: str | None
    action: str
    actor: str
    details: str
    timestamp: datetime


class BenchmarkRunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True, protected_namespaces=("model_validate", "model_dump"))

    id: str
    benchmark: str
    split: str
    model_name: str
    checkpoint_sha256: str | None
    sample_count: int
    status: str
    metrics: dict
    provenance: dict
    created_at: datetime


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    username: str
    role: str
    is_active: bool
    created_at: datetime


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


class InferenceJobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    mission_id: str
    job_type: str
    status: str
    payload: dict
    result: dict | None
    error: str | None
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None


class ModelRegistryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    version: str
    task: str
    input_type: str
    output_type: str
    capabilities: str
    status: str
    performance_notes: str


class MissionSummaryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    title: str
    query_text: str
    mode: str
    region_key: str
    status: str
    is_demo: bool
    saved: bool
    created_at: datetime
    updated_at: datetime


class MissionDetailOut(MissionSummaryOut):
    model_config = ConfigDict(protected_namespaces=("model_validate", "model_dump"))

    result: dict | None
    confidence: dict | None
    workflow: dict | None
    query_understanding: dict | None
    validation: dict | None
    region: dict
    observations: list[ObservationOut]
    evidence_items: list[EvidenceOut]
    execution_steps: list[ExecutionStepOut]
    model_executions: list[ModelExecutionOut]
    raster_assets: list[RasterAssetOut]
    output_artifacts: list[OutputArtifactOut]


class AnalyzeRequest(BaseModel):
    mode: str
    region_key: str
    query_text: str
    title: str | None = None


class ValidateInputsRequest(BaseModel):
    mode: str
    region_key: str


class UnderstandQueryRequest(BaseModel):
    query_text: str


class FeedbackRequest(BaseModel):
    saved: bool | None = None
    user_feedback: str | None = None


class RegionOut(BaseModel):
    key: str
    label: str
    description: str
    bbox: list[float]
    modes: list[str]
    observations: list[ObservationOut]
    metadata_source: str | None = None


class KGNode(BaseModel):
    id: str
    type: str
    label: str
    detail: dict


class KGEdge(BaseModel):
    source: str
    target: str
    relationship: str
    detail: dict


class KnowledgeGraphOut(BaseModel):
    mission_id: str
    nodes: list[KGNode]
    edges: list[KGEdge]


class ExternalObservationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    region_key: str
    source: str
    signal_type: str
    observed_at: datetime
    geometry: dict
    value: float
    unit: str
    notes: str


class CorrelationOut(BaseModel):
    region_key: str
    trend_slope_per_day: float
    spatial_overlap: bool
    support_level: str
    strength: float
    narrative: str
    disclaimer: str
    external_points: list[ExternalObservationOut]
