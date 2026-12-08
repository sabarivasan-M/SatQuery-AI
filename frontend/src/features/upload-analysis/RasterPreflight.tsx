import { useState } from 'react';
import { api } from '../../api/client';
import type { RasterPreflightResult, SingleImageResult, SingleImageTask } from '../../api/client';
import { Button } from '../../components/Button';
import { Panel } from '../../components/Panel';

export function RasterPreflight() {
  const [mode, setMode] = useState('single_image');
  const [result, setResult] = useState<RasterPreflightResult>();
  const [error, setError] = useState('');
  const [checking, setChecking] = useState(false);
  const [running, setRunning] = useState(false);
  const [prediction, setPrediction] = useState<SingleImageResult>();
  const box = prediction?.region?.fractional_box;
  const comparison = prediction?.sensor_comparison;

  async function infer(task: SingleImageTask | 'bitemporal' | 'bitemporal_question' | 'fusion') {
    if (!result?.mission_id) return;
    setRunning(true);
    setError('');
    setPrediction(undefined);
    try {
      if (task === 'fusion') {
        setPrediction(await api.runFusion(result.mission_id));
      } else if (task === 'bitemporal' || task === 'bitemporal_question') {
        setPrediction(await api.runBitemporal(result.mission_id, task === 'bitemporal_question'));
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
    for (const key of ['primary_acquired_at', 'secondary_acquired_at', 'prepare_query']) {
      const text = data.get(key);
      if (typeof text === 'string' && !text.trim()) data.delete(key);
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
                  Sensor modality
                  <select name={`${role}_modality`} className={selectClass}>
                    {(mode === 'optical_sar'
                      ? role === 'secondary' ? ['sar'] : ['optical', 'multispectral']
                      : ['optical', 'multispectral', 'sar']).map((option) => (
                      <option value={option} key={option}>{option}</option>
                    ))}
                  </select>
                </label>
                {mode === 'bi_temporal' && (
                  <label className="block text-xs">
                    Acquisition timestamp with timezone
                    <input required name={`${role}_acquired_at`} placeholder="2025-05-01T06:00:00Z" className={selectClass} />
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
            {result.mission_id && <p>Mission {result.mission_id} saved.</p>}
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
                <Button disabled={running} type="button" onClick={() => infer('sar_flood')}>Map possible flooding</Button>
                <Button disabled={running} type="button" onClick={() => infer('sar_flood_vqa')}>Answer saved flood question</Button>
              </div>
            )}
            {result.mission_id && mode === 'single_image' && result.assets[0]?.modality === 'multispectral' && (
              <div className="flex flex-wrap gap-2">
                <Button disabled={running} type="button" onClick={() => infer('multispectral_flood')}>Map flooding from nine bands</Button>
                <Button disabled={running} type="button" onClick={() => infer('multispectral_flood_vqa')}>Answer saved flood question</Button>
              </div>
            )}
            {result.mission_id && mode === 'bi_temporal' && result.assets[0]?.modality !== 'sar' && (
              <div className="flex flex-wrap gap-2">
                <Button disabled={running} type="button" onClick={() => infer('bitemporal')}>Map potential change</Button>
                <Button disabled={running} type="button" onClick={() => infer('bitemporal_question')}>Answer saved change question</Button>
              </div>
            )}
            {result.mission_id && mode === 'optical_sar' && result.assets[0]?.modality === 'multispectral' && (
              <Button disabled={running} type="button" onClick={() => infer('fusion')}>Map possible flooding with both sensors</Button>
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
                    {index === 0 && box && (
                      <div aria-hidden="true" className="pointer-events-none absolute border-2 border-yellow-300"
                        style={{
                          left: `${box[0] * 100}%`, top: `${box[1] * 100}%`,
                          width: `${(box[2] - box[0]) * 100}%`, height: `${(box[3] - box[1]) * 100}%`,
                        }}
                      />
                    )}
                    {index === 0 && prediction?.mask_png_base64 && (
                      <img
                        src={`data:image/png;base64,${prediction.mask_png_base64}`}
                        alt={mode === 'bi_temporal' ? 'Predicted change overlay' : 'Predicted flooding overlay'}
                        className="pointer-events-none absolute inset-0 h-full w-full"
                      />
                    )}
                  </div>
                  <figcaption>
                    {asset.modality} · {asset.crs} · {asset.width} × {asset.height} pixels · {asset.bands.length} bands
                  </figcaption>
                </figure>
              ))}
            </div>
            {result.alignment && (
              <p>
                Shared valid coverage {(100 * result.alignment.primary_coverage).toFixed(1)}% of the primary and{' '}
                {(100 * result.alignment.secondary_coverage).toFixed(1)}% of the secondary.
              </p>
            )}
          </div>
        )}
      </form>
    </Panel>
  );
}
