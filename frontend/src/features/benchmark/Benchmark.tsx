import { useState } from 'react';
import { api } from '../../api/client';
import { useAsync } from '../../hooks/useAsync';
import { TopBar } from '../../layout/AppShell';
import { Panel } from '../../components/Panel';
import { Button } from '../../components/Button';
import { StatusBadge } from '../../components/StatusBadge';
import { ErrorState, LoadingState } from '../../components/States';

function formatMetricValue(value: unknown): string {
  if (typeof value === 'number') {
    return Number.isInteger(value) ? value.toLocaleString() : value.toFixed(4);
  }
  if (typeof value === 'object' && value !== null) {
    return Object.entries(value)
      .map(([k, v]) => `${k}: ${typeof v === 'number' ? v.toFixed(3) : JSON.stringify(v)}`)
      .join(' · ');
  }
  return String(value);
}

export function Benchmark() {
  const { data: runs, loading, error, reload } = useAsync(() => api.listBenchmarks(), []);
  const { data: models } = useAsync(() => api.listModels(), []);
  const [busy, setBusy] = useState(false);

  async function handleRunSystem() {
    setBusy(true);
    try {
      await api.runSystemBenchmark();
      reload();
    } finally {
      setBusy(false);
    }
  }

  async function handleSync() {
    setBusy(true);
    try {
      await api.syncBenchmarks();
      reload();
    } finally {
      setBusy(false);
    }
  }

  const systemRuns = runs?.filter((r) => r.benchmark === 'system') ?? [];
  const datasetRuns = runs?.filter((r) => r.benchmark !== 'system') ?? [];

  return (
    <div className="flex flex-1 flex-col overflow-hidden">
      <TopBar
        title="Benchmark / Evaluation"
        subtitle="Recorded dataset evaluations, cloud-ablation runs, and live system benchmarks."
        actions={
          <>
            <Button variant="secondary" disabled={busy} onClick={handleSync}>Sync Local Reports</Button>
            <Button variant="primary" loading={busy} onClick={handleRunSystem}>Run System Benchmark</Button>
          </>
        }
      />
      <div className="flex-1 overflow-y-auto p-8">
        <div className="mx-auto max-w-5xl space-y-5">
          {loading && <LoadingState label="Loading recorded evaluations…" />}
          {error && <ErrorState message={error} onRetry={reload} />}

          {systemRuns.length > 0 && (
            <Panel eyebrow="System Telemetry" title="Routing, Calibration & Trace Benchmarks">
              {systemRuns.map((run) => (
                <div key={run.id} className="space-y-3">
                  <div className="flex items-center justify-between text-xs text-ink-muted">
                    <span>{run.model_name} · split: {run.split} ({run.sample_count} cases)</span>
                    <StatusBadge status={run.status} />
                  </div>
                  <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                    {Object.entries(run.metrics).map(([key, val]) => (
                      <div key={key} className="rounded border border-border-subtle bg-surface-raised p-2.5">
                        <div className="text-[10px] uppercase tracking-wide text-ink-muted">{key.replace(/_/g, ' ')}</div>
                        <div className="mt-1 font-mono text-sm font-bold text-ink-primary">{formatMetricValue(val)}</div>
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </Panel>
          )}

          <Panel eyebrow="Dataset Evaluations" title="Recorded Benchmark Runs">
            {datasetRuns.length === 0 && !loading && (
              <p className="text-sm text-ink-secondary">No dataset evaluation runs recorded yet. Click "Sync Local Reports" to load local checkpoint and pilot metrics.</p>
            )}
            <div className="divide-y divide-border-subtle">
              {datasetRuns.map((run) => (
                <div key={run.id} className="py-3.5 space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <div className="text-[13px] font-semibold text-ink-primary">
                        {run.benchmark.replace(/_/g, ' ').toUpperCase()} — {run.model_name}
                      </div>
                      <div className="font-mono text-[11px] text-ink-muted">
                        split: {run.split} · samples: {run.sample_count}
                        {run.checkpoint_sha256 ? ` · sha256: ${run.checkpoint_sha256.slice(0, 12)}…` : ''}
                      </div>
                    </div>
                    <StatusBadge status={run.status} />
                  </div>
                  {Object.keys(run.metrics).length > 0 && (
                    <div className="grid grid-cols-1 gap-2 sm:grid-cols-3 text-xs">
                      {Object.entries(run.metrics).map(([k, v]) => (
                        <div key={k} className="rounded border border-border-subtle bg-surface-raised px-2.5 py-1.5">
                          <span className="text-ink-muted">{k.replace(/_/g, ' ')}: </span>
                          <span className="font-mono text-ink-primary">{formatMetricValue(v)}</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </div>
          </Panel>

          <Panel eyebrow="Model Registry" title="Registered Services">
            <div className="divide-y divide-border-subtle">
              {models?.map((m) => (
                <div key={m.id} className="flex items-center justify-between py-2.5">
                  <div>
                    <div className="text-[13px] font-semibold text-ink-primary">{m.task.replace(/_/g, ' ')}</div>
                    <div className="text-xs text-ink-muted">{m.name} · v{m.version}</div>
                  </div>
                  <StatusBadge status={m.status} />
                </div>
              ))}
            </div>
          </Panel>
        </div>
      </div>
    </div>
  );
}
