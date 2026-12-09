-- Initial PostgreSQL + PostGIS schema for SatQuery AI (schema version 1).
-- Matches SQLAlchemy models in backend/app/db/models.py and adds spatial geometry support.

CREATE EXTENSION IF NOT EXISTS postgis;

CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS missions (
    id VARCHAR PRIMARY KEY,
    title VARCHAR NOT NULL,
    query_text TEXT NOT NULL,
    mode VARCHAR NOT NULL,
    region_key VARCHAR NOT NULL,
    status VARCHAR NOT NULL DEFAULT 'pending',
    is_demo BOOLEAN NOT NULL DEFAULT TRUE,
    saved BOOLEAN NOT NULL DEFAULT FALSE,
    user_feedback TEXT,
    result JSONB,
    confidence JSONB,
    workflow JSONB,
    query_understanding JSONB,
    validation JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_missions_region_key ON missions (region_key);

CREATE TABLE IF NOT EXISTS observations (
    id VARCHAR PRIMARY KEY,
    mission_id VARCHAR REFERENCES missions(id),
    region_key VARCHAR NOT NULL,
    name VARCHAR NOT NULL,
    sensor_type VARCHAR NOT NULL,
    modality VARCHAR NOT NULL,
    role VARCHAR NOT NULL DEFAULT 'single',
    acquisition_time TIMESTAMPTZ NOT NULL,
    crs VARCHAR NOT NULL DEFAULT 'EPSG:4326',
    resolution_m DOUBLE PRECISION NOT NULL,
    bands JSONB NOT NULL,
    footprint_geometry JSONB NOT NULL,
    preprocessing VARCHAR NOT NULL,
    image_path VARCHAR NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_observations_region_key ON observations (region_key);

CREATE TABLE IF NOT EXISTS uploaded_regions (
    key VARCHAR PRIMARY KEY,
    label VARCHAR NOT NULL,
    description TEXT NOT NULL,
    bbox JSONB,
    modes JSONB NOT NULL,
    metadata_source VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS raster_assets (
    id VARCHAR PRIMARY KEY,
    mission_id VARCHAR NOT NULL REFERENCES missions(id),
    region_key VARCHAR NOT NULL REFERENCES uploaded_regions(key),
    role VARCHAR NOT NULL,
    original_name VARCHAR NOT NULL,
    storage_key VARCHAR,
    sha256 VARCHAR(64) NOT NULL,
    preview_path VARCHAR,
    raster_metadata JSONB NOT NULL,
    acquisition_time TIMESTAMPTZ,
    sensor_metadata JSONB NOT NULL DEFAULT '{}'::jsonb
);
CREATE INDEX IF NOT EXISTS ix_raster_assets_mission_id ON raster_assets (mission_id);
CREATE INDEX IF NOT EXISTS ix_raster_assets_region_key ON raster_assets (region_key);

CREATE TABLE IF NOT EXISTS execution_steps (
    id VARCHAR PRIMARY KEY,
    mission_id VARCHAR NOT NULL REFERENCES missions(id),
    step_index INTEGER NOT NULL,
    stage VARCHAR NOT NULL,
    service_name VARCHAR NOT NULL,
    status VARCHAR NOT NULL DEFAULT 'waiting',
    input_summary TEXT NOT NULL DEFAULT '',
    output_summary TEXT NOT NULL DEFAULT '',
    warnings JSONB NOT NULL DEFAULT '[]'::jsonb,
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS model_executions (
    step_id VARCHAR PRIMARY KEY REFERENCES execution_steps(id),
    implementation VARCHAR NOT NULL,
    inference_kind VARCHAR NOT NULL,
    version VARCHAR,
    checkpoint VARCHAR,
    parameters JSONB
);

CREATE TABLE IF NOT EXISTS output_artifacts (
    id VARCHAR PRIMARY KEY,
    execution_step_id VARCHAR NOT NULL REFERENCES model_executions(step_id),
    kind VARCHAR NOT NULL,
    storage_key VARCHAR NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_output_artifacts_execution_step_id ON output_artifacts (execution_step_id);

CREATE TABLE IF NOT EXISTS model_registry (
    id VARCHAR PRIMARY KEY,
    name VARCHAR NOT NULL,
    version VARCHAR NOT NULL,
    task VARCHAR NOT NULL,
    input_type VARCHAR NOT NULL,
    output_type VARCHAR NOT NULL,
    capabilities TEXT NOT NULL,
    status VARCHAR NOT NULL DEFAULT 'available',
    performance_notes TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_model_registry_task ON model_registry (task);

CREATE TABLE IF NOT EXISTS evidence (
    id VARCHAR PRIMARY KEY,
    mission_id VARCHAR NOT NULL REFERENCES missions(id),
    type VARCHAR NOT NULL,
    source_service VARCHAR NOT NULL,
    title VARCHAR NOT NULL,
    description TEXT NOT NULL,
    geometry JSONB,
    metrics JSONB,
    supporting_observation_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    validation_status VARCHAR NOT NULL DEFAULT 'supported',
    strength DOUBLE PRECISION NOT NULL DEFAULT 0.5
);

CREATE TABLE IF NOT EXISTS audit_log (
    id VARCHAR PRIMARY KEY,
    mission_id VARCHAR,
    action VARCHAR NOT NULL,
    actor VARCHAR NOT NULL DEFAULT 'system',
    details TEXT NOT NULL DEFAULT '',
    timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS external_observations (
    id VARCHAR PRIMARY KEY,
    region_key VARCHAR NOT NULL,
    source VARCHAR NOT NULL,
    signal_type VARCHAR NOT NULL,
    observed_at TIMESTAMPTZ NOT NULL,
    geometry JSONB NOT NULL,
    value DOUBLE PRECISION NOT NULL,
    unit VARCHAR NOT NULL,
    notes TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS ix_external_observations_region_key ON external_observations (region_key);

INSERT INTO schema_migrations (version) VALUES (1) ON CONFLICT (version) DO NOTHING;
