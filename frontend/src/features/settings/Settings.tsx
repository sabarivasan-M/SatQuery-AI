import { useAsync } from '../../hooks/useAsync';
import { api } from '../../api/client';
import { TopBar } from '../../layout/AppShell';
import { Panel } from '../../components/Panel';

export function Settings() {
  const health = useAsync(() => api.health(), []);

  return (
    <div className="flex flex-1 flex-col overflow-hidden">
      <TopBar title="Settings" subtitle="Environment configuration, persistence, and runtime information." />
      <div className="flex-1 overflow-y-auto p-8">
        <div className="mx-auto max-w-3xl space-y-5">
          <Panel eyebrow="Environment" title="Backend connection">
            <div className="space-y-1.5 font-mono text-xs">
              <div>Status: <span className="text-ok">{health.data?.status ?? 'checking…'}</span></div>
              <div>Mode: <span className="text-accent">{health.data?.mode ?? '—'}</span></div>
              <div>API base: {import.meta.env.VITE_API_BASE ?? 'http://localhost:8000'}</div>
            </div>
          </Panel>

          <Panel eyebrow="Data layer" title="Persistence architecture">
            <p className="text-sm text-ink-secondary">
              Missions, native GeoTIFF assets, model executions, output artifacts, audit logs, and benchmark runs
              are persisted via SQLAlchemy with additive migrations for both SQLite and PostgreSQL+PostGIS
              (`SATQUERY_DATABASE_URL`).
            </p>
          </Panel>

          <Panel eyebrow="Display" title="Units &amp; presentation">
            <div className="space-y-2 text-sm text-ink-secondary">
              <div className="flex items-center justify-between border-b border-border-subtle pb-2">
                <span>Area units</span><span className="font-mono text-ink-primary">Hectares (ha) / km²</span>
              </div>
              <div className="flex items-center justify-between border-b border-border-subtle pb-2">
                <span>Coordinate reference</span><span className="font-mono text-ink-primary">Native CRS / EPSG:4326</span>
              </div>
              <div className="flex items-center justify-between">
                <span>Theme</span><span className="font-mono text-ink-primary">Dark (mission console)</span>
              </div>
            </div>
          </Panel>

          <Panel eyebrow="Runtime" title="Inference &amp; provenance">
            <ul className="space-y-1.5 text-sm text-ink-secondary">
              <li>• Native GeoTIFF uploads preserve original bytes and SHA-256 checksums outside the public static tree.</li>
              <li>• Trained models (TinyRS, RemoteCLIP, Grounding DINO, OSCD, STURM) are checksum-verified and cached in memory.</li>
              <li>• Confidence scores combine observable model calibration, evidence strength, and geospatial alignment checks.</li>
            </ul>
          </Panel>
        </div>
      </div>
    </div>
  );
}
