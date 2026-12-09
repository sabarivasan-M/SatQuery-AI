import type {
  BenchmarkRun,
  CorrelationResult,
  ExternalObservation,
  KnowledgeGraph,
  MissionDetail,
  MissionSummary,
  Mode,
  ModelRegistryEntry,
  QueryUnderstanding,
  Region,
  ValidateInputsResponse,
} from './types';

const API_BASE = import.meta.env.VITE_API_BASE ?? 'http://localhost:8000';

export interface RasterPreflightResult {
  mission_id?: string;
  assets: {
    modality: string;
    modality_source?: string;
    acquisition_source?: string | null;
    acquired_at?: string | null;
    crs: string;
    width: number;
    height: number;
    bands: unknown[];
    preview_png_base64: string;
    provenance?: {
      sensor?: string | null;
      platform?: string | null;
      sidecar?: string | null;
    };
  }[];
  alignment: {
    primary_coverage: number;
    secondary_coverage: number;
    coregistration?: {
      status: string;
      estimated_shift_px: [number, number];
      estimated_shift_m: number;
      zero_shift_correlation: number | null;
      peak_correlation: number | null;
    };
  } | null;
}

export interface BenchmarkInspectResult {
  benchmark: string;
  sample_id: string;
  width: number;
  height: number;
  channels: string[];
  coordinate_space: string;
  pixel_extent: [number, number, number, number];
  crs: null;
  affine: null;
  preview_png_base64: string;
}

export type SingleImageTask =
  'vqa' | 'caption' | 'scene_classification' | 'grounding' | 'object_grounding' |
  'sar_flood' | 'multispectral_flood' | 'sar_flood_vqa' | 'multispectral_flood_vqa' |
  'sar_vqa' | 'multispectral_vqa';
export interface SingleImageResult {
  answer: string;
  model: string;
  mask_png_base64?: string;
  sensor_comparison?: {
    both_predicted_flood: number;
    optical_only_predicted_flood: number;
    sar_only_predicted_flood: number;
    neither_predicted_flood: number;
  };
  region?: {
    pixel_box: [number, number, number, number];
    fractional_box: [number, number, number, number];
  } | null;
  regions?: {
    pixel_box: [number, number, number, number];
    fractional_box: [number, number, number, number];
    score?: number;
  }[];
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const isFormData = typeof FormData !== 'undefined' && init?.body instanceof FormData;
  const headers: Record<string, string> = {};
  if (!isFormData) {
    headers['Content-Type'] = 'application/json';
  }
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: { ...headers, ...(init?.headers as Record<string, string> | undefined) },
  });
  if (!res.ok) {
    const body = await res.text().catch(() => '');
    throw new Error(`${res.status} ${res.statusText}: ${body}`);
  }
  return res.json() as Promise<T>;
}

export function assetUrl(imagePath: string): string {
  return `${API_BASE}/static/imagery/${imagePath}`;
}

export function rasterAssetPreviewUrl(assetId: string): string {
  return `${API_BASE}/api/rasters/assets/${encodeURIComponent(assetId)}/preview`;
}

export function artifactUrl(artifactId: string, download = false): string {
  return `${API_BASE}/api/artifacts/${encodeURIComponent(artifactId)}${download ? '?download=true' : ''}`;
}

export const api = {
  rasterPreflight: (body: FormData) =>
    request<RasterPreflightResult>('/api/rasters/preflight', { method: 'POST', body }),
  listBenchmarkSamples: () =>
    request<Record<string, string[]>>('/api/rasters/benchmark-samples'),
  inspectBenchmarkImage: (benchmark: string, sampleId: string) =>
    request<BenchmarkInspectResult>(
      `/api/rasters/benchmark-inspect/${encodeURIComponent(benchmark)}/${encodeURIComponent(sampleId)}`,
    ),
  runSingleImage: (missionId: string, task: SingleImageTask) =>
    request<SingleImageResult>(`/api/missions/${encodeURIComponent(missionId)}/single-image-inference`, {
      method: 'POST',
      body: JSON.stringify({ task }),
    }),
  runBitemporal: (
    missionId: string,
    answerQuestion = false,
    mode: 'binary' | 'directional' | 'cdvqa' | 'sar_change' = 'binary',
  ) =>
    request<SingleImageResult>(`/api/missions/${encodeURIComponent(missionId)}/bitemporal-inference`, {
      method: 'POST', body: JSON.stringify({ answer_question: answerQuestion, mode }),
    }),
  runFusion: (
    missionId: string,
    mode: 'flood_fusion' | 'cross_sensor_change' | 'builtup_fusion' | 'general_flood_fusion' | 'cross_modal_vqa' = 'flood_fusion',
  ) =>
    request<SingleImageResult>(`/api/missions/${encodeURIComponent(missionId)}/optical-sar-inference`, {
      method: 'POST', body: JSON.stringify({ mode }),
    }),

  health: () => request<{ status: string; mode: string }>('/api/health'),

  understandQuery: (query_text: string) =>
    request<QueryUnderstanding>('/api/understand-query', { method: 'POST', body: JSON.stringify({ query_text }) }),

  validateInputs: (mode: Mode, region_key: string) =>
    request<ValidateInputsResponse>('/api/validate-inputs', {
      method: 'POST',
      body: JSON.stringify({ mode, region_key }),
    }),

  analyze: (mode: Mode, region_key: string, query_text: string, title?: string) =>
    request<MissionDetail>('/api/analyze', {
      method: 'POST',
      body: JSON.stringify({ mode, region_key, query_text, title }),
    }),

  uploadAndAnalyze: (formData: FormData) =>
    request<MissionDetail>('/api/upload-and-analyze', {
      method: 'POST',
      body: formData,
    }),

  listMissions: () => request<MissionSummary[]>('/api/missions'),
  getMission: (id: string) => request<MissionDetail>(`/api/missions/${id}`),
  runMissionOrchestrator: (id: string) =>
    request<MissionDetail>(`/api/missions/${encodeURIComponent(id)}/run-orchestrator`, { method: 'POST' }),
  updateMissionFeedback: (id: string, body: { saved?: boolean; user_feedback?: string }) =>
    request<MissionSummary>(`/api/missions/${id}/feedback`, { method: 'PATCH', body: JSON.stringify(body) }),

  getKnowledgeGraph: (missionId: string) => request<KnowledgeGraph>(`/api/knowledge-graph/${missionId}`),

  generateReport: (missionId: string) =>
    request<{ mission_id: string; format: string; content: string }>(`/api/report/${missionId}`, { method: 'POST' }),

  listModels: () => request<ModelRegistryEntry[]>('/api/models'),
  listBenchmarks: () => request<BenchmarkRun[]>('/api/benchmarks'),
  syncBenchmarks: () => request<{ ingested_count: number }>('/api/benchmarks/sync', { method: 'POST' }),
  runSystemBenchmark: () => request<BenchmarkRun>('/api/benchmarks/run-system', { method: 'POST' }),

  listRegions: () => request<Region[]>('/api/regions'),
  getRegion: (key: string) => request<Region>(`/api/regions/${key}`),
  externalObservations: (key: string) => request<ExternalObservation[]>(`/api/regions/${key}/external-observations`),
  correlate: (key: string) => request<CorrelationResult>(`/api/regions/${key}/correlate`, { method: 'POST' }),
};
