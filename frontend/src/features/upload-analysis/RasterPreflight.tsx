import { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { api } from '../../api/client';
import type { BenchmarkInspectResult, RasterPreflightResult, SingleImageResult, SingleImageTask } from '../../api/client';
import { Button } from '../../components/Button';
import { Panel } from '../../components/Panel';

export function RasterPreflight() {
  const navigate = useNavigate();
  const [mode, setMode] = useState('single_image');
  const [result, setResult] = useState<RasterPreflightResult>();
  const [error, setError] = useState('');
  const [checking, setChecking] = useState(false);
  const [running, setRunning] = useState(false);
  const [prediction, setPrediction] = useState<SingleImageResult>();
  const [benchmarkSamples, setBenchmarkSamples] = useState<Record<string, string[]>>({});
  const [benchmarkName, setBenchmarkName] = useState('');
  const [sampleId, setSampleId] = useState('');
  const [benchmarkResult, setBenchmarkResult] = useState<BenchmarkInspectResult>();
  const [benchmarkError, setBenchmarkError] = useState('');
  const box = prediction?.region?.fractional_box;
  const comparison = prediction?.sensor_comparison;

  useEffect(() => {
    api.listBenchmarkSamples()
      .then((data) => {
        setBenchmarkSamples(data);
        const firstBench = Object.keys(data)[0];
        if (firstBench) {
          setBenchmarkName(firstBench);
          setSampleId(data[firstBench][0] ?? '');
        }
      })
      .catch(() => {});
  }, []);

  async function infer(
    task: SingleImageTask | 'bitemporal' | 'bitemporal_question' | 'bitemporal_directional' | 'bitemporal_cdvqa' | 'bitemporal_sar' | 'fusion' | 'cross_sensor_change' | 'builtup_fusion' | 'general_flood_fusion' | 'cross_modal_vqa',
  ) {
    if (!result?.mission_id) return;
    setRunning(true);
    setError('');
    setPrediction(undefined);
    try {
      if (task === 'fusion') {
        setPrediction(await api.runFusion(result.mission_id, 'flood_fusion'));
      } else if (task === 'cross_sensor_change' || task === 'builtup_fusion' || task === 'general_flood_fusion' || task === 'cross_modal_vqa') {
        setPrediction(await api.runFusion(result.mission_id, task));
      } else if (task === 'bitemporal' || task === 'bitemporal_question') {
        setPrediction(await api.runBitemporal(result.mission_id, task === 'bitemporal_question', 'binary'));
      } else if (task === 'bitemporal_directional') {
        setPrediction(await api.runBitemporal(result.mission_id, true, 'directional'));
      } else if (task === 'bitemporal_cdvqa') {
        setPrediction(await api.runBitemporal(result.mission_id, true, 'cdvqa'));
      } else if (task === 'bitemporal_sar') {
        setPrediction(await api.runBitemporal(result.mission_id, false, 'sar_change'));
      } else {
        setPrediction(await api.runSingleImage(result.mission_id, task));
      }
    } catch (failure) {
      setError((failure as Error).message);
    } finally {
      setRunning(false);
    }
  }

  async function submit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setResult(undefined);
    setPrediction(undefined);
    setError('');
    const data = new FormData(event.currentTarget);
    for (const key of ['primary_modality', 'secondary_modality', 'primary_acquired_at', 'secondary_acquired_at', 'prepare_query']) {
      const text = data.get(key);
      if (typeof text === 'string' && !text.trim()) data.delete(key);
    }
    for (const key of ['primary_sidecar', 'secondary_sidecar']) {
      const file = data.get(key);
      if (file instanceof File && file.size === 0) data.delete(key);
    }
    setChecking(true);
    try {
      setResult(await api.rasterPreflight(data));
    } catch (failure) {
      setError((failure as Error).message);
    } finally {
      setChecking(false);
    }
  }

  const selectClass = 'w-full rounded-md border border-border-subtle bg-surface-raised p-2 text-sm';
  return (
    <Panel title="Validate native GeoTIFF inputs">
      <form onSubmit={submit} onChange={() => { setResult(undefined); setError(''); }} className="space-y-4">
        <fieldset disabled={checking || running} className="space-y-4">
          <label className="block text-xs">
            Input configuration
            <select name="mode" value={mode} onChange={(event) => setMode(event.target.value)} className={selectClass}>
              <option value="single_image">Single image</option>
              <option value="bi_temporal">Before and after</option>
              <option value="optical_sar">Optical and SAR</option>
            </select>
          </label>
          <div className="grid gap-4 sm:grid-cols-2" key={mode}>
            {(mode === 'single_image' ? ['primary'] : ['primary', 'secondary']).map((role) => (
              <div key={role} className="space-y-2">
                <label className="block text-xs">
                  {role === 'primary' ? 'Primary GeoTIFF' : 'Secondary GeoTIFF'}
                  <input type="file" name={role} accept=".tif,.tiff" required className={selectClass} />
                </label>
                <label className="block text-xs">
                  Sensor modality (optional — auto-detected if in tags/sidecar)
                  <select name={`${role}_modality`} defaultValue="" className={selectClass}>
                    <option value="">Auto-detect from GeoTIFF / sidecar</option>
                    {(mode === 'optical_sar'
                      ? role === 'secondary' ? ['sar'] : ['optical', 'multispectral']
                      : ['optical', 'multispectral', 'sar']).map((option) => (
                      <option value={option} key={option}>{option}</option>
                    ))}
                  </select>
                </label>
                <label className="block text-xs">
                  Metadata / STAC sidecar JSON (optional)
                  <input type="file" name={`${role}_sidecar`} accept=".json" className={selectClass} />
                </label>
                {mode === 'bi_temporal' && (
                  <label className="block text-xs">
                    Acquisition timestamp (optional if in tags/sidecar)
                    <input name={`${role}_acquired_at`} placeholder="2025-05-01T06:00:00Z" className={selectClass} />
                  </label>
                )}
              </div>
            ))}
          </div>
          <label className="block text-xs">
            Query to save with these inputs (optional)
            <textarea
              name="prepare_query"
              maxLength={2000}
              placeholder="Leave blank to validate without saving."
              className={selectClass}
            />
          </label>
        </fieldset>
        <Button disabled={checking || running} loading={checking} type="submit">Validate rasters</Button>
        {error && <p role="alert" className="text-xs text-bad">{error}</p>}
        {result && (
          <div role="status" className="space-y-2 text-sm text-ink-secondary">
            <p>Raster validation passed.</p>
            {result.mission_id && (
              <div className="flex flex-wrap items-center gap-2">
                <span>Mission {result.mission_id} saved.</span>
                <Button
                  type="button"
                  variant="primary"
                  disabled={running}
                  onClick={async () => {
                    if (!result.mission_id) return;
                    setRunning(true);
                    setError('');
                    try {
                      await api.runMissionOrchestrator(result.mission_id);
                      navigate(`/workspace/${result.mission_id}`);
                    } catch (failure) {
                      setError((failure as Error).message);
                      setRunning(false);
                    }
                  }}
                >
                  Run Automatic Agentic Workflow →
                </Button>
                <Button type="button" variant="secondary" onClick={() => navigate(`/workspace/${result.mission_id}`)}>
                  Open Workspace →
                </Button>
                <Button type="button" variant="ghost" onClick={() => navigate(`/knowledge-graph/${result.mission_id}`)}>
                  Knowledge Graph →
                </Button>
              </div>
            )}
            {result.mission_id && mode === 'single_image' && result.assets[0]?.modality !== 'sar' && (
              <div className="flex flex-wrap gap-2">
                <Button disabled={running} type="button" onClick={() => infer('vqa')}>Answer saved question</Button>
                <Button disabled={running} type="button" onClick={() => infer('caption')}>Describe scene</Button>
                <Button disabled={running} type="button" onClick={() => infer('scene_classification')}>Classify scene</Button>
                <Button disabled={running} type="button" onClick={() => infer('grounding')}>Find region from saved query</Button>
                <Button disabled={running} type="button" onClick={() => infer('object_grounding')}>Detect object box</Button>
              </div>
            )}
            {result.mission_id && mode === 'single_image' && result.assets[0]?.modality === 'sar' && (
              <div className="flex flex-wrap gap-2">
                <Button disabled={running} type="button" onClick={() => infer('sar_vqa')}>Answer general SAR question</Button>
                <Button disabled={running} type="button" onClick={() => infer('sar_flood')}>Map possible flooding</Button>
                <Button disabled={running} type="button" onClick={() => infer('sar_flood_vqa')}>Answer saved flood question</Button>
              </div>
            )}
            {result.mission_id && mode === 'single_image' && result.assets[0]?.modality === 'multispectral' && (
              <div className="flex flex-wrap gap-2">
                <Button disabled={running} type="button" onClick={() => infer('multispectral_vqa')}>Answer multispectral question</Button>
                <Button disabled={running} type="button" onClick={() => infer('multispectral_flood')}>Map flooding from nine bands</Button>
                <Button disabled={running} type="button" onClick={() => infer('multispectral_flood_vqa')}>Answer saved flood question</Button>
              </div>
            )}
            {result.mission_id && mode === 'bi_temporal' && result.assets[0]?.modality !== 'sar' && (
              <div className="flex flex-wrap gap-2">
                <Button disabled={running} type="button" onClick={() => infer('bitemporal')}>Map potential change</Button>
                <Button disabled={running} type="button" onClick={() => infer('bitemporal_question')}>Answer saved change question</Button>
                <Button disabled={running} type="button" onClick={() => infer('bitemporal_directional')}>Map building gain/loss</Button>
                <Button disabled={running} type="button" onClick={() => infer('bitemporal_cdvqa')}>Answer general CDVQA</Button>
              </div>
            )}
            {result.mission_id && mode === 'bi_temporal' && result.assets[0]?.modality === 'sar' && (
              <Button disabled={running} type="button" onClick={() => infer('bitemporal_sar')}>Map SAR backscatter change</Button>
            )}
            {result.mission_id && mode === 'optical_sar' && (
              <div className="flex flex-wrap gap-2">
                {result.assets[0]?.modality === 'multispectral' && (
                  <Button disabled={running} type="button" onClick={() => infer('fusion')}>Map possible flooding with both sensors</Button>
                )}
                <Button disabled={running} type="button" onClick={() => infer('general_flood_fusion')}>General optical–SAR flood map</Button>
                <Button disabled={running} type="button" onClick={() => infer('builtup_fusion')}>Map built-up with optical–SAR</Button>
                <Button disabled={running} type="button" onClick={() => infer('cross_modal_vqa')}>Answer cross-modal question</Button>
                <Button disabled={running} type="button" onClick={() => infer('cross_sensor_change')}>Map cross-sensor structural change</Button>
              </div>
            )}
            {running && <p>Running the trained model locally…</p>}
            {prediction && <p><strong>{prediction.model}</strong> · {prediction.answer}</p>}
            {comparison && (
              <div>
                <p>Experimental flood map. The optical-only model scored higher on the held-out event.</p>
                <ul className="list-disc pl-5">
                  <li>Both flagged flooding · {comparison.both_predicted_flood.toLocaleString()} pixels</li>
                  <li>Optical alone flagged flooding · {comparison.optical_only_predicted_flood.toLocaleString()} pixels</li>
                  <li>SAR alone flagged flooding · {comparison.sar_only_predicted_flood.toLocaleString()} pixels</li>
                  <li>Neither flagged flooding · {comparison.neither_predicted_flood.toLocaleString()} pixels</li>
                </ul>
              </div>
            )}
            <div className="grid gap-3 sm:grid-cols-2">
              {result.assets.map((asset, index) => (
                <figure key={index}>
                  <div className="relative inline-block max-w-full">
                    <img
                      src={`data:image/png;base64,${asset.preview_png_base64}`}
                      alt={`${asset.modality} raster preview`}
                      className="block h-auto max-h-52 w-auto max-w-full rounded-md bg-black"
                    />
                    {index === 0 && (prediction?.regions?.length ? prediction.regions : (box ? [{ fractional_box: box }] : [])).map((item, bIdx) => (
                      <div key={bIdx} aria-hidden="true" className="pointer-events-none absolute border-2 border-yellow-300"
                        style={{
                          left: `${item.fractional_box[0] * 100}%`, top: `${item.fractional_box[1] * 100}%`,
                          width: `${(item.fractional_box[2] - item.fractional_box[0]) * 100}%`,
                          height: `${(item.fractional_box[3] - item.fractional_box[1]) * 100}%`,
                        }}
                      />
                    ))}
                    {index === 0 && prediction?.mask_png_base64 && (
                      <img
                        src={`data:image/png;base64,${prediction.mask_png_base64}`}
                        alt={mode === 'bi_temporal' ? 'Predicted change overlay' : 'Predicted flooding overlay'}
                        className="pointer-events-none absolute inset-0 h-full w-full"
                      />
                    )}
                  </div>
                  <figcaption>
                    {asset.modality} ({asset.modality_source ?? 'user_provided'}) · {asset.crs} · {asset.width} × {asset.height} pixels · {asset.bands.length} bands
                    {asset.acquired_at && ` · ${asset.acquired_at} (${asset.acquisition_source ?? 'user'})`}
                    {asset.provenance?.sensor && ` · ${asset.provenance.sensor}`}
                  </figcaption>
                </figure>
              ))}
            </div>
            {result.alignment && (
              <p>
                Shared valid coverage {(100 * result.alignment.primary_coverage).toFixed(1)}% of the primary and{' '}
                {(100 * result.alignment.secondary_coverage).toFixed(1)}% of the secondary.
                {result.alignment.coregistration && (
                  <>
                    {' '}Co-registration: {result.alignment.coregistration.status}
                    {' '}(shift [{result.alignment.coregistration.estimated_shift_px.join(', ')}] px / {result.alignment.coregistration.estimated_shift_m} m).
                  </>
                )}
              </p>
            )}
          </div>
        )}
      </form>

      {Object.keys(benchmarkSamples).length > 0 && (
        <div className="mt-6 border-t border-border-subtle pt-4 space-y-3">
          <div className="text-xs font-semibold uppercase tracking-wide text-ink-muted">
            Benchmark Pixel-Space Inspector
          </div>
          <div className="grid gap-3 sm:grid-cols-3">
            <select
              value={benchmarkName}
              onChange={(e) => {
                const next = e.target.value;
                setBenchmarkName(next);
                setSampleId(benchmarkSamples[next]?.[0] ?? '');
                setBenchmarkResult(undefined);
              }}
              className={selectClass}
            >
              {Object.keys(benchmarkSamples).map((name) => (
                <option key={name} value={name}>{name}</option>
              ))}
            </select>
            <select value={sampleId} onChange={(e) => setSampleId(e.target.value)} className={selectClass}>
              {(benchmarkSamples[benchmarkName] ?? []).map((id) => (
                <option key={id} value={id}>{id}</option>
              ))}
            </select>
            <Button
              type="button"
              variant="secondary"
              onClick={async () => {
                setBenchmarkError('');
                try {
                  setBenchmarkResult(await api.inspectBenchmarkImage(benchmarkName, sampleId));
                } catch (err) {
                  setBenchmarkError((err as Error).message);
                }
              }}
            >
              Inspect benchmark sample
            </Button>
          </div>
          {benchmarkError && <p className="text-xs text-bad">{benchmarkError}</p>}
          {benchmarkResult && (
            <div className="flex items-start gap-4 text-xs text-ink-secondary">
              <img
                src={`data:image/png;base64,${benchmarkResult.preview_png_base64}`}
                alt={benchmarkResult.sample_id}
                className="h-28 w-28 rounded border border-border-subtle object-contain bg-black"
              />
              <div className="space-y-1 font-mono">
                <div>{benchmarkResult.benchmark} / {benchmarkResult.sample_id}</div>
                <div>Extent: [{benchmarkResult.pixel_extent.join(', ')}] ({benchmarkResult.coordinate_space})</div>
                <div>Channels: {benchmarkResult.channels.join(', ')}</div>
                <div>CRS / Affine: none (pixel-space only)</div>
              </div>
            </div>
          )}
        </div>
      )}
    </Panel>
  );
}
