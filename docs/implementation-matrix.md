# SatQuery AI implementation matrix

Baseline audited at commit `ecab01e` in the existing local checkout of vino_pdl. The separate reference repository was unavailable from this environment.

| Phase | Existing files | Status and acceptance evidence |
| --- | --- | --- |
| 1. Ingestion | `backend/app/api/routes/missions.py`, `backend/app/services/input_validation.py` | The legacy upload route assigns placeholder metadata. The new `backend/app/services/raster_ingestion.py` provides a local GeoTIFF inspection CLI. Uploads preserve original bytes and check affine GeoTIFF metadata. The standalone inspector supports aspect-preserving previews. Pair alignment and the switch to native observations in GUI analysis are pending. |
| 2. Persistence | `backend/app/db/models.py`, `backend/app/db/session.py` | SQLite schema version 1 adds durable upload regions, raster provenance, execution records and an output-artifact schema. Automated tests cover upgrading an existing database and reopening an uploaded mission. |
| 3. Adaptation | `backend/app/services/remoteclip.py`, `backend/app/services/adaptation_manifest.py` | Official RemoteCLIP checkpoint downloaded and checksum-verified. Optical RGB candidate ranking and scene-grouped dataset preparation are implemented. A rank-8 optical RGB adapter trained locally and was evaluated against RemoteCLIP and general-purpose CLIP on the same 60-image EuroSAT test subset. Production workflow dispatch and task-specific scoring are pending. |
| 4. Single-image intelligence | `backend/app/services/tinyrs.py`, `backend/app/api/routes/single_image.py` | Trained TinyRS VQA and captioning and adapted RemoteCLIP classification run from native optical missions. Trained region retrieval and separate SAR and nine-band Sentinel-2 flood models also run. General SAR and multispectral question answering, precise grounding, and benchmark scoring remain open. |
| 5. Temporal intelligence | `backend/app/services/optical_change.py`, `backend/app/api/routes/bitemporal.py` | Trained binary optical change baseline deployed for native pairs. OSCD held-out evaluation and source-grid masks verified. Semantic gain/loss and CDVQA remain pending. |
| 6. Optical-SAR fusion | `backend/app/services/optical_sar_fusion.py`, `backend/app/api/routes/optical_sar.py`, `backend/scripts/train_sturm_fusion.py`, `frontend/src/features/upload-analysis/RasterPreflight.tsx` | Experimental Sentinel-2/Sentinel-1 flood segmentation with real feature fusion and paired ablation. Built-up mapping, calibration, and unseen-sensor evaluation remain open. |
| 7. Orchestration | `backend/app/orchestration/orchestrator.py`, `backend/app/orchestration/workflow_planner.py` | Nine-stage pipeline and step records. Executable trained-model dispatch and provenance are pending. |
| 8. Evidence and confidence | `backend/app/services/evidence.py`, `backend/app/services/confidence.py`, `backend/app/services/knowledge_graph.py`, `backend/app/api/routes/missions.py` | Prototype evidence, confidence, graph and Markdown reports. Calibration and trained-model evidence are pending. |
| 9. Benchmarking | `frontend/src/features/benchmark/Benchmark.tsx` | Benchmark UI exists. Dataset adapters, official protocols, evaluation outputs and dashboard integration are pending. |
| 10. Production | `backend/app/main.py`, `frontend/src/App.tsx`, `railway.json` | FastAPI and React prototype. Production authentication, resource authorization, durable jobs, containers and CI are pending. |

## Evaluation/Judging Criteria

| Evaluation | Evidence required |
| --- | --- |
| VRSBench and RSVQA | Predictions and scores on the prescribed public splits using the applicable official protocols. VRSBench also covers captioning and grounding. |
| CDVQA | Change VQA predictions and scores on the prescribed split. |
| BigEarthNet.txt or authorized multisensor alternative | Dataset provenance, split manifests and held-out model evaluation. Report base, remote-sensing pretrained and locally adapted results when each is available. |
| Optical-SAR | Optical-only, SAR-only and fused results on the same held-out observations. |
| ISRO/SAC | Task-specific judging on co-registered Cartosat-2S and RISAT pairs. Reference annotations remain with the evaluator. |
| System | Routing accuracy, execution trace fidelity, calibration and inference performance. |

Official weights, normalization details and split identifiers are pending the evaluator's materials.

## Local inputs

Place authorized originals in the ignored `data/` directory at repository root.

- `data/samples/` for a small optical GeoTIFF, a small SAR GeoTIFF, a co-registered optical-SAR pair and a before/after pair. A sample may serve more than one role. Include original product sidecars and a short note identifying sensor, pair roles, acquisition dates, and band order or SAR polarizations.
- `data/benchmarks/<dataset>/` for official benchmark exports, annotations and split files. Preserve the archive layout after extraction. If you have a file named BigEarthNet.txt, include it with its source and a note describing how it points to image files.
- `data/checkpoints/<model>/` for any licensed checkpoint already available, with its config, processor files and model source or revision.

Start with small original TIFFs and metadata. They are enough for ingestion checks. Training and evaluation require separate datasets, checkpoints and compute.

## Phase 1 verification

Install the dependencies from `backend/requirements.txt`. From `backend/`, run:

```powershell
python -m app.services.raster_ingestion ..\data\samples\observation.tif
python -m unittest discover -s tests -v
```

The inspector reports native dimensions, band types and descriptions, nodata, CRS, affine coefficients, pixel size in CRS units, transformed corners and raw raster tags. Raw tags alone do not establish acquisition time or sensor provenance. The inspector performs metadata preflight only. Original input pixels remain in the source file.

Three tests passed with Rasterio 1.4.4 using generated GeoTIFF fixtures. They cover native metadata, missing georeferencing and disguised non-TIFF content. Real satellite products, public benchmark inputs and the web upload flow still need verification.

## Public satellite samples

| Local file | Source | Observed result |
| --- | --- | --- |
| `data/samples/RGB.byte.tif` | [Rasterio 1.4.4 fixture](https://github.com/rasterio/rasterio/blob/1.4.4/tests/data/RGB.byte.tif) | Passed inspection. EPSG:32618, 791 × 718, three uint8 bands. Its separate RGBA preview retained the aspect ratio and represented invalid pixels as transparent. |
| `data/samples/budapest_sar_vv.tif` | [Budapest Sentinel-1 VV sample](https://github.com/va-sar/sar-optical-fusion#-sample-data-included) | Rejected by affine GeoTIFF preflight. The upstream sample is a raw GRD crop. It remains available as a negative ingest fixture. |

The samples are for ingest testing. They are unrelated observations with no common pair metadata. The CLI accepts an optional `--preview ../data/samples/observation.preview.png` argument to create a display PNG at a new path.

## Phase 2 persistence verification

Both FastAPI startup and `python seed.py` apply the additive SQLite migration. Schema version 1 adds `uploaded_regions`, `raster_assets`, `model_executions` and `output_artifacts`. Existing missions remain readable. Historical uploads lack native original files and their provenance cannot be reconstructed from the preview.

New uploads store original bytes under `backend/uploads/` outside the public static tree. Mission details expose the checksum, raster metadata and actual execution records. TIFF raster assets store observed CRS, affine coefficients, native dimensions and bands after validation. The legacy analysis still relies on synthetic observation metadata, identified with `legacy_prototype`. The raster asset leaves unverified acquisition time unset. Prototype execution records identify actual heuristic services and leave model version, checkpoint and parameters unset. Artifact records are ready for later workflows to populate.

The persistence tests cover idempotent database upgrade, preservation of an existing mission, byte-for-byte GeoTIFF preservation, native metadata retrieval after reconnecting, heuristic execution provenance, and cleanup when the second input is invalid. No dataset or checkpoint was required for this phase. The real analysis path, trained provenance and artifact producers remain pending.

## Phase 3 audit and model setup

Phase 1 has native GeoTIFF preflight, preservation and preview generation. Live analysis still needs native metadata, supported pair alignment, SAR preprocessing and approved benchmark pixel-space handling. Phase 2 has durable region, raster and heuristic execution records. Verified acquisition and sensor provenance, trained execution metadata, and artifact producers remain open.

[RemoteCLIP](https://github.com/ChenDelong1999/RemoteCLIP) ViT-B/32 is the remote-sensing pretrained optical RGB baseline, using the upstream Apache-2.0 project release. Its author-trained image-text representation supports cosine ranking of candidate scene descriptions. Free-form VQA, sensor-specific SAR and multispectral inference, grounding and change reasoning require additional components. The checkpoint is pinned to [the author release revision](https://huggingface.co/chendelong/RemoteCLIP/tree/bf1d8a3ccf2ddbf7c875705e46373bfe542bce38) and checked against the published SHA-256 before loading. No local fine-tuning was performed.

From `backend/`, install `requirements-ml.txt` and run:

```powershell
python -m app.services.remoteclip ../data/samples/RGB.byte.preview.png --modality optical_rgb --checkpoint ../data/checkpoints/RemoteCLIP-ViT-B-32.pt --candidate "A satellite image showing rivers and vegetation." --candidate "A satellite image showing an airport runway." --candidate "A satellite image showing dense urban development."
python -m unittest discover -s tests -v
```

The adaptation manifest tool accepts a local JSONL export with `image`, `caption`, `scene_id`, `split`, `source` and `license`. A prepared image must be RGB PNG or JPEG relative to the image root. Supply dataset-defined split assignments and scene-group identifiers before running `python -m app.services.adaptation_manifest INDEX IMAGE_ROOT OUTPUT`. The tool records content hashes and rejects images or declared scene groups shared across splits. It cannot detect every re-encoding, nearby crop or erroneous scene identifier. Local training, adapter checkpoints and baseline-versus-adapted comparisons are pending.

The CPU smoke test completed against the Rasterio optical preview with the verified weights. Candidate similarities were 0.236431 for airport runway, 0.232823 for rivers and vegetation, and 0.216610 for dense urban development. There is no reference answer for this test or calibrated confidence. Eleven automated tests passed, including the seven previously implemented ingestion/persistence tests.
On the upstream airport demo image, RemoteCLIP ranked the airport description first (cosine similarity 0.285774), ahead of the lakeside building (0.224255) and stadium (0.185354) candidates. This is a known-example smoke test.

## Ordered phase acceptance

Phase 1 remains the active phase. `POST /api/rasters/preflight` and the upload screen validate single, bi-temporal and optical–SAR GeoTIFF inputs. The endpoint stages bounded TIFF files under generated temporary names, checks native metadata, accepts declared sensor and acquisition provenance, rejects incompatible modality and chronology, and removes staging files after request completion. Pair coverage is estimated symmetrically from bounded reprojected valid-data masks. The aligned-window reader reprojects native bands onto the primary grid with nearest-neighbor sampling and returns masks. Reprojection establishes a common map grid and does not independently establish physical co-registration.

Verification includes 14 passing backend tests, a successful Vite production build, and HTTP checks using the downloaded optical GeoTIFF (200, EPSG:32618) and raw radar crop (422, missing usable georeferencing). Aligned values, dimensions, data types and symmetric overlap were checked on generated pair fixtures.

Phase 1 still requires acceptance on real compatible optical–SAR and bi-temporal pairs, benchmark pixel-space handling, metadata provenance beyond user declaration, and use of the validated assets as inputs to web analysis. The legacy prototype mission route does not consume the preflight result. Phase 2 and Phase 3 prototypes are in the workspace and their full acceptance remains pending.
Preflight responses include aspect-preserving previews of each native input grid. The public optical HTTP smoke test also verified that the preview decodes as a PNG.

## Native ingestion and persistence acceptance run

- Phase 1 native ingestion passed on ten real STURM-Fusion Sentinel-1/Sentinel-2 pairs. Each had matching EPSG:32630 grids and full shared valid coverage. Aligned reads preserved nine multispectral and two SAR bands. The sample files came from the author's public Dataset.zip at revision `8df8637431787b67654aee64f2c3b1438b4fdcb2`.
- The before/after preflight passed on 256 × 256 native 10 m, three-band windows from Sentinel-2 L2A products S2A_30TXM_20240502_0_L2A and S2B_30TXM_20240507_0_L2A. Earth Search item IDs, acquisition timestamps, source asset URLs and the crop window are recorded in `data/samples/sentinel-temporal/pair.json`. The original tiles were not downloaded in full.
- Official VRSBench validation image P1022_0015.png was provisioned from revision `6cee2968fd752a6d51c6cb2d18dded2bc0baa218` with its source path and checksum. The manifest-based loader reported a 512 × 512 pixel extent with no CRS, affine transform, acquisition date or spatial resolution.
- Phase 2 preparation saves the original files, their hashes, the native metadata, the query and a pending mission. Real pair uploads returned HTTP 200 and exposed two original asset records when the mission was reopened. A Rasterio/GDAL preprocessing execution and private validation manifest artifact are also recorded. The test suite verified their association and read the stored manifest back.
- The frontend production build succeeded and all 16 backend tests passed. Native prepared missions remain pending until an executable trained workflow is available. Model fine-tuning, task-specific inference, calibration and scoring remain open.

## Phase 3 optical adaptation acceptance run

The local adapter was trained on EuroSAT RGB, whose authors publish the dataset under MIT. The inputs were the published Google-split [MTEB EuroSAT RGB release](https://huggingface.co/datasets/mteb/eurosat-rgb/tree/da02b77448e750b3b034e0b5da008167b9706571), verified against pinned Parquet checksums. Seed 42 sampled six examples per class from each split (60 train, 60 validation, 60 held-out test). The manifest records selected row indexes and image hashes and rejects byte-identical cross-split samples. It does not independently establish geographic disjointness from the original RemoteCLIP pretraining corpus.

The rank-8 residual adapter was fitted on frozen RemoteCLIP embeddings using cross-entropy against ten fixed scene-description prompts. The highest validation accuracy selected epoch 8 before scoring the test subset. This is supervised optical RGB scene classification.

| Model | Top-1 on the same 60-image test subset |
| --- | ---: |
| General-purpose OpenAI CLIP ViT-B/32 | 24/60 (40.0%) |
| RemoteCLIP ViT-B/32 | 20/60 (33.3%) |
| RemoteCLIP with the local rank-8 adapter | 34/60 (56.7%) |

The adapter reloaded successfully for CLI inference. The smoke image produced a ranking for all ten prompts. The full experiment artifacts are saved under `data/checkpoints/eurosat-remoteclip-comparison-seed42/`. The inference smoke output is under `data/checkpoints/eurosat-remoteclip-rank8-seed42/`. These experiments do not score the complete EuroSAT split or any required VQA, grounding, temporal, or fusion benchmark.

Reproduce from `backend/` with the three published Parquet files named `train.parquet`, `validation.parquet`, and `test.parquet` in the dataset directory. Use the official RemoteCLIP and OpenAI checkpoint files documented above and a new output directory.

```powershell
python -m app.services.eurosat_adaptation ../data/benchmarks/eurosat-rgb ../data/checkpoints/RemoteCLIP-ViT-B-32.pt ../data/checkpoints/eurosat-reproduction --per-class 6 --epochs 10 --seed 42 --openai-checkpoint ../data/checkpoints/openai-clip/ViT-B-32.pt
```

## Phase 4 single-image inference

On the upload screen, save a query with a native single GeoTIFF and select a trained single-image task. `POST /api/missions/{id}/single-image-inference` requires a prepared native mission and verifies the stored raster checksum. Optical RGB uses explicit red, green, and blue band interpretations. A multispectral asset can use this optical path when those interpretations are present. SAR is rejected by this RGB workflow.

- Scene classification uses the trained RemoteCLIP/EuroSAT rank-8 adapter and its fixed vocabulary. Cosine similarity is a ranking score.
- Visual question answering and captioning load the author's [TinyRS checkpoint](https://huggingface.co/aybora/Qwen2-VL-TinyRS/tree/cc3c15bb320ea27079db250c95d1867e6819a14d) from `data/checkpoints/tinyrs/` in CPU bfloat16 mode. The author safetensors hash is checked before loading. Prompts and generation are local.
- Completed runs persist the actual checkpoint revision and identifier, task parameters, source raster checksum, and a private prediction artifact. The upload screen displays the result alongside the raster preview. The inference service has no heuristic fallback. No calibrated confidence or spatial localization is produced by this path.

The scene classifier ran successfully from a prepared mission using the public optical TIFF. Seventeen backend tests passed, including rejection of unsupported SAR before model loading. The frontend production build succeeded.

Run the optional real checkpoint integration smoke test from `backend/` with `python -m scripts.smoke_single_image`. It prepares the documented single-date Sentinel-2 crop in a temporary SQLite database and checks VQA, captioning, and saved execution/artifact records through the ASGI API. The outputs are written into the ignored samples directory. This script requires the locally downloaded TinyRS checkpoint and the documented Sentinel-2 crop.

The real HTTP smoke run completed successfully with both models loaded from local author checkpoints. TinyRS answered "yes" when asked whether the Sentinel-2 crop shows agricultural fields and generated a scene caption. Caption decoding reached its token limit and retained complete sentences. The smoke run verified two distinct trained execution records and two prediction artifacts after reopening the mission. See `data/samples/tinyrs-phase4-smoke.json` for exact responses and provenance. The sample has no reference caption or evaluation annotation, so this run verifies integration only.

### Phase 4 text-guided region retrieval

The single-image web workflow now supports a referring expression using the verified RemoteCLIP checkpoint. The tool ranks nine overlapping optical windows and persists the top window, cosine score, original-raster pixel bounds, and checkpoint provenance. The upload screen overlays the selected window on its preview. A window is deliberately coarse and can be returned even when the object is absent. No object presence, segmentation, geospatial area, or calibrated confidence is inferred.

On the native optical TIFF, the saved result used source-pixel bounds [395, 179, 791, 538] for the query about a river or large body of water. The real model run verified that the box remained inside the native 791 × 718 image and reloaded with the mission and trained execution record. All 17 automated backend tests passed and Vite built the frontend.

A separate sanity check used VRSBench validation sample P1022_0015.png, question 2372, "The harbor on the right side." The predicted window had 0.124 IoU against the axis-aligned envelope of the annotated object corners. This single example illustrates the coarse localization limit. It is not an official VRSBench score. Exact records are in `data/samples/grounding-smoke.json` and `data/benchmarks/vrsbench/grounding-single-sample.json`.

### Phase 4 single-image SAR experiment

A two-channel CNN consumes native 128 × 128 float32 VV/VH inputs from the STURM-Fusion Sentinel-1 preprocessing pipeline. It produces a flood mask in radar pixel coordinates and the fraction of valid pixels classified as possible flooding. The upload screen overlays the mask on the source preview. Inputs outside the declared STURM product contract are rejected. This specialist does not answer arbitrary SAR questions or accept generic GRD products.

Training used 40 published STURM-Fusion radar tiles and their masks, extracted by byte range from Dataset.zip at revision `8df8637431787b67654aee64f2c3b1438b4fdcb2`. Seed 42 selected separate events for train (EMSR492 and EMSR292, 20 tiles), validation (EMSR279, 10), and test (EMSR554, 10). This is a project-defined subset. Label rasters were mapped to the corresponding SAR grids by nearest-neighbor resampling after detecting one-pixel offsets. The loss and metrics compare flood class 1 with background class 0 and exclude other reference classes and nodata. The validation fold selected epoch 9 and threshold 0.35 from the configured candidates. Flood IoU was 0.393 on validation and 0.217 on the held-out event. The latter is evidence of limited transfer in this experiment.

The checkpoint, event manifest, and learning curve are in `data/checkpoints/sturm-sar-cnn-seed42/`. From `backend/` reproduce with `python -m app.services.sar_flood ../data/benchmarks/sturm-sar-subset ../data/checkpoints/sturm-sar-reproduction --epochs 12`. Credit Taylor Millin-Reade (STURM-Fusion) and Notarangelo et al. (STURM-Flood, CC BY 4.0). The dataset contains modified Copernicus Sentinel data.
The web smoke test ran on held-out tile EMSR554_AOI03_03_03_1_2.tif. The API returned a 128 × 128 RGBA mask, reported 27.2% of valid pixels as possible flooding, and persisted the trained execution and prediction artifact. All 18 backend tests passed and the frontend production build succeeded.

### Phase 4 nine-band multispectral flood experiment

The separate Sentinel-2 specialist consumes all nine native STURM-Fusion multispectral bands, preserving their dataset order and casting numeric values to float32 for model computation. Only the browser derivative is rendered as display imagery. The same event-grouped 20/10/10 tile selection used for the SAR model supplied the matched optical tiles and labels. Reference classes other than flood and background, nodata, and pixels outside mask coverage were excluded. Validation selected epoch 7 and threshold 0.5. Validation flood IoU was 0.588. Test flood IoU was 0.506 on ten optical tiles from event EMSR554. This is a project-defined subset and the two sensors can have different valid pixel coverage.

The app exposes this specialist as "Map flooding from nine bands" on a prepared two-dimensional multispectral mission with one image. It draws a mask in source pixels and records nine input bands in the execution parameters. This path supports the STURM-Fusion Sentinel-2 preprocessing contract. General multispectral VQA and arbitrary spectral encodings remain unverified.

Reproduce from `backend/` with `python -m app.services.sar_flood ../data/benchmarks/sturm-sar-subset ../data/checkpoints/sturm-multispectral-reproduction --modality multispectral --epochs 12`. The saved checkpoint, validation log and manifest are in `data/checkpoints/sturm-multispectral-cnn-seed42/`.
The web smoke test verified both the new nine-band model and the unchanged two-band SAR checkpoint on the matching held-out tile. Both routes returned a 128 × 128 mask and recorded the trained execution. All 19 backend tests passed and the frontend production build succeeded. The models produced 1.8% and 27.2% predicted flood coverage respectively on this tile. These independent single-sensor predictions are not a fusion result.

### Phase 4 optical VQA benchmark pilot

The CLI `scripts.evaluate_rsvqa` scores TinyRS answers against the pinned CC BY 4.0 [RSVQA-LR-2k validation subset](https://huggingface.co/datasets/dmarsili/RSVQA-LR-2k/tree/35de41f26170edda2ccc4f88c0f62f641bb9e1f1), a redistribution of the [RSVQA project data](https://rsvqa.sylvainlobry.com/). It records the verified dataset and model checksums, selected row indices, image hashes, questions, reference answers and predictions. Seed 42 selects two questions apiece for rural/urban, counting, presence and comparison using question wording, with distinct image hashes across the eight examples. Scoring normalizes case, whitespace and terminal punctuation before exact match. It does not award semantic partial credit. The pilot is not the official test protocol, and overlap with the pretrained model's training data has not been established.

From `backend/`, with the pinned validation Parquet in the dataset directory, run:

```powershell
python -m scripts.evaluate_rsvqa ../data/benchmarks/rsvqa-lr-2k/validation.parquet ../data/checkpoints/tinyrs ../data/benchmarks/rsvqa-lr-2k/tinyrs-single-pilot-seed42.json
```

An initial batched run scored 1/8 exact matches. A paired diagnostic using the same image and question produced malformed text in the batch and the correct answer in single-image decoding. That run is retained only as a diagnostic and does not represent the web path. The final evaluator decodes one image and question at a time. All 19 automated backend tests passed.

The [original RSVQA-LR release](https://zenodo.org/records/6344334) is in `data/benchmarks/rsvqa-lr-official/`. All four files matched the published checksums. The verified index links 10,004 active test questions to their reference answers and 100 active TIFF images. It is preparation for the official evaluation. Generate a new copy from `backend/` using:

```powershell
python -m scripts.prepare_rsvqa_test ../data/benchmarks/rsvqa-lr-official ../data/benchmarks/rsvqa-lr-official/test-index-reproduction.jsonl
```
The corrected single-image run scored 4/8 exact matches (50%) on the same eight validation samples: 1/2 rural/urban, 0/2 counting, 1/2 presence, and 2/2 comparison. This small, stratified pilot is not representative of the full official test set. The official test assets are prepared; no model score has been recorded for that split.

### Phase 4 supervised optical answer-head experiment

The experiment uses the original [RSVQA-LR release](https://zenodo.org/records/6344334), with the train, validation, and test metadata and image ZIP provisioned locally. It checks that published image identifiers do not overlap between splits. The fixed seed samples 24 training, 10 validation, and 10 test tiles and up to eight questions per tile and category. This experiment covers rural/urban, yes/no presence, and yes/no comparison. Counting is outside its answer vocabulary.

The image-conditioned head learns from frozen RemoteCLIP image and question features. It is compared on the identical selected test questions with a separately trained question-only control. The highest validation exact-match count selects the training epoch for each model. The test data does not select knobs in the run. Image-id disjointness does not establish geographic disjointness or the absence of upstream pretraining overlap.

From `backend/`, run:

```powershell
python -m scripts.train_rsvqa_head ../data/benchmarks/rsvqa-lr-official ../data/checkpoints/RemoteCLIP-ViT-B-32.pt ../data/checkpoints/rsvqa-head-reproduction --epochs 15
```

The supervised run used 408 training questions, 170 validation questions and 170 test questions. The image-and-question head matched 133/170 (78.2%) and the question-only head matched 132/170 (77.6%). Their rural/urban scores were 8/10 and 5/10, presence scores were 71/80 and 70/80, and comparison scores were 54/80 and 57/80. The one-answer overall advantage is too small to establish a reliable gain from imagery on this subset. The experimental model was left out of web dispatch. The model, both learning curves, selected examples and per-question outputs are in `data/checkpoints/rsvqa-closed-head-seed42/`. All 19 existing backend tests passed.
The training-set majority answer per category matched 122/170 (71.8%). In the paired comparison, the image-and-question head corrected ten errors made by the question-only model, while the question-only model corrected nine errors made by the image-and-question head.

### Phase 4 BigEarthNet.txt SAR presence pilot

The official [BigEarthNet.txt](https://huggingface.co/datasets/BIFOLD-BigEarthNetv2-0/BigEarthNet.txt/tree/ca9abaacca39e8cc1e32d8b2555ce20d37f14b68) annotations were downloaded and checksum-verified. Small byte ranges of the [public grouped Austrian Sentinel-1 archive](https://huggingface.co/datasets/seosiju/BigEarthNet-S1/tree/1ef1c0da4a7559b2c3c0ee2bc861350e72edae29) yielded 228 VV/VH pairs. The provenance manifest retains archive member names, source ranges and individual raster checksums. The join verified common polarization grids and preserved the published annotation split. It matched 209 patches and 416 binary presence questions, with 246 train, 92 validation, and 78 test questions.

The lightweight presence model learned from native VV/VH distribution and spatial summaries plus hashed question text. It computed input standardization from training patches and selected the epoch using validation only. On 39 held-out patches and 78 questions, the SAR-and-question head matched 52/78 (66.7%) and its question-only control matched 56/78 (71.8%). The radar features did not improve this pilot, so the head remains an off-web research checkpoint. Image IDs are disjoint; geographic separation beyond published assignments and transfer to other SAR products were not verified.

From `backend/`, reproduce with the downloaded data:

```powershell
python -m scripts.prepare_bigearthnet_sar ../data/benchmarks/bigearthnet-txt/BigEarthNet.txt.parquet ../data/benchmarks/bigearthnet-txt/s1-recovered ../data/benchmarks/bigearthnet-txt/reproduced-sar-presence.jsonl
python -m scripts.train_bigearthnet_sar_head ../data/benchmarks/bigearthnet-txt/reproduced-sar-presence.jsonl ../data/benchmarks/bigearthnet-txt/s1-recovered ../data/checkpoints/bigearthnet-sar-presence-reproduction
```

The checkpoint and per-question evaluation are in `data/checkpoints/bigearthnet-sar-presence-seed42/`.

### Phase 4 pretrained SAR encoder comparison

The second SAR VQA experiment keeps the same questions and published split membership and replaces the handcrafted radar summaries with a frozen [TorchGeo Sentinel-1 MoCo ResNet-50](https://huggingface.co/torchgeo/resnet50_sentinel1_all_moco/tree/e79862c667853c10a709bdd77ea8ffbad0e0f1cf). The encoder checkpoint is checksum-pinned. It uses the published VV/VH order, resizing, center crop and dB normalization. A 32-component PCA projection was fitted only on the training patch embeddings. The answer head and a separate question-only control were selected using validation. The previously viewed test subset is reused for exploratory comparison, so the outcome is not an independent confirmation.

From `backend/`, reproduce with:

```powershell
python -m scripts.train_bigearthnet_sar_head ../data/benchmarks/bigearthnet-txt/sar-presence-manifest.jsonl ../data/benchmarks/bigearthnet-txt/s1-recovered ../data/checkpoints/bigearthnet-sar-moco-reproduction --moco-checkpoint ../data/checkpoints/resnet50_sentinel1_all_moco-906e4356.pth
```

The MoCo image-and-question head matched 48/78 (61.5%) and its question-only control matched 54/78 (69.2%). The previous statistics-based radar head matched 52/78 on these examples. Neither radar experiment exceeded its own question-only control. The MoCo experiment is not enabled in the app. The model head, PCA basis, encoder hash, learning curves, and per-question predictions are under `data/checkpoints/bigearthnet-sar-moco-seed42/`. All 19 automated backend tests passed.

### Phase 4 object-sized grounding boxes

The optical upload workflow now offers a separate object-box action using the official [Grounding DINO Tiny checkpoint](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71). Its checkpoint hash and score thresholds are recorded. Candidates are clipped to the source extent and degenerate boxes are rejected. If no candidate meets the threshold, the action returns without a box. The coarse RemoteCLIP window action remains available. Grounding DINO is a general-purpose detector, and its candidate scores are uncalibrated.

A fixed VRSBench validation pilot compared the two approaches on eight distinct images, including the earlier harbor example and seven additional seeded samples. IoU uses the axis-aligned envelope of the reference corners. Grounding DINO had mean IoU 0.289 and 3/8 predictions at or above 0.50. RemoteCLIP windows had mean IoU 0.097 and 0/8 at or above 0.50. The harbor example remained poor (0.071 for Grounding DINO versus 0.124 for RemoteCLIP). This small pilot is not an official VRSBench score.

From `backend/`, reproduce the pilot with:

```powershell
python -m scripts.evaluate_grounding_pilot ../data/benchmarks/vrsbench/grounding-pilot-selection.json ../data/checkpoints/RemoteCLIP-ViT-B-32.pt ../data/checkpoints/grounding-dino-tiny ../data/benchmarks/vrsbench/grounding-pilot-reproduction.json
```
The real web smoke test verified that the new action ran on the native Landsat fixture, stored its model and source provenance and reopened with the same box. The river query produced a very broad candidate [10, 4, 766, 711] on the 791 × 718 source, so this smoke test confirms integration, not precise river localization. All 21 backend tests passed and the frontend production build succeeded.

### Phase 4 flood questions from native SAR and multispectral masks

The saved native mission can pass a flood question to the correct single-sensor STURM checkpoint. Requests are limited to predicted flood presence, pixel coverage, and image-relative location. The answer is assembled from the trained mask, not from a generic RGB language model or unverified geographic area. The result includes the flood and valid pixel counts, the densest image sectors when requested, source-grid overlay, checkpoint provenance, and an explicit label for mask-derived statistics. Unsupported area, temporal, and forecast queries are rejected.

The same held-out scene ran through both APIs. SAR labeled 4,463/16,384 pixels (27.2%), concentrated in the central sector. The nine-band optical model labeled 302/16,384 (1.8%), concentrated in the upper-right sector. The responses match the respective persisted masks. The difference is model disagreement and neither number is a confirmed flood measurement. See `data/benchmarks/sturm-sar-subset/flood-vqa-smoke.json`. All 24 backend tests passed and the frontend production build succeeded.

## Phase 5 trained bi-temporal optical change baseline

The native upload screen can save an optical before/after mission and run a trained binary change model. The backend verifies both original checksums and acquisition order, reuses the validated raster alignment path, consumes the original RGB bands with one per-band stretch across both dates, and predicts on the before-image grid. It persists the dated source records, model hash, threshold, shared valid-pixel count, predicted change count, source-pixel extent and mask overlay. The primary grid is limited to 1024 × 1024 pixels for this baseline. The symmetric model detects potential change but cannot identify semantic change, growth, loss, or change direction.

The OSCD RGB experiment used [the published RGB mirror](https://huggingface.co/datasets/blanchon/OSCD_RGB/tree/ac2502d7cc5ca016bb1a30a6a6c2ff6d628e7c58), sourced from the [original Onera dataset](https://rcdaudt.github.io/oscd/). Of the 14 published training pairs, 11 were used for fitting and 3 for validation; all 10 published test pairs were used for scoring. Seed 42 fixed the split and crop sampling. The validation scenes selected epoch 6 and cutoff 0.75. The trained model reached micro change IoU 0.199 and F1 0.331 on the test pairs, compared with 0.149 IoU and 0.260 F1 for a validation-tuned absolute RGB-difference baseline. This baseline has substantial false positives and misses. It does not provide a CDVQA score or a calibrated confidence estimate.

Reproduce from `backend/`:

```powershell
python -m scripts.train_oscd_change ../data/benchmarks/oscd-rgb ../data/checkpoints/oscd-change-reproduction --epochs 8
```

Model weights, source-image hashes, split assignments, training metrics and the comparator are in `data/checkpoints/oscd-change-cnn-seed42/`. Phase 4 limitations remain recorded above. Semantic gain/loss, change-based VQA, and CDVQA evaluation remain open in Phase 5.
The native Sentinel-2 web smoke test returned a 256 × 256 before-grid overlay and stored both input identities, the trained execution and the prediction artifact. The returned mask marked 46,132 of 65,536 pixels (70.4%); the pair has no reference change mask, and this is not verified land-cover change. All 26 backend tests passed and the frontend production build succeeded.

### Phase 5 directional building change experiment

The [PerASCD processed SECOND release](https://huggingface.co/datasets/SathShen/PerASCD-datasets/tree/c50fab55c275ffa55c113565af54cfa73e2bd709) supplies separate before/after semantic labels for changed regions. Its [dataset specification](https://github.com/SathShen/PerASCD/blob/master/utils/dataset.py) maps building to class 5 and unchanged to class 0. A transition into building is a gain, a transition out is a loss, and other changes are outside this model's two target classes. One-sided unchanged annotations are excluded. Counts are in pixels because the selected benchmark chips do not provide geospatial measurement metadata.

The selection used 24 published training pairs to fit the model, six other published training pairs to select the epoch and probability cutoff, and 12 published validation pairs as untouched evaluation examples. This is a fixed project-defined subset of the author's split, not a full benchmark result. Every sampled member passed the archive CRC check and has a recorded SHA-256 digest. Training swaps dates and exchanges gain/loss targets during augmentation. The model is intended for SECOND-style high-resolution RGB pairs. No transfer claim is made for the Sentinel-2 web workflow.

Reproduce from `backend/`:

```powershell
python -m scripts.train_directional_change ../data/benchmarks/second-directional ../data/checkpoints/second-building-direction-reproduction --epochs 8
```

The selected model used epoch 5 and cutoff 0.50. On the 12 held-out pairs, building gain IoU was 0.201 and building loss IoU was 0.136 (macro directional IoU 0.169). On the fixed reloaded demo pair 10516.png, the model predicted 0 gain pixels and 7,903 loss pixels, compared with 0 gains and 7,284 losses in the reference. The red overlay is the model output and reports no geographic area. The checkpoint, source selection, curves, and demo are in `data/checkpoints/second-building-direction-seed42/`. The directional checkpoint is not routed to the native web app because performance on native imagery and transfer between resolutions are unverified. All 29 backend tests passed.

### Phase 5 change questions and CDVQA building-direction pilot

The native optical before/after workflow adds an explicit saved-question action. It supports whether any pixels were flagged, where flagged pixels concentrate, and what fraction of shared valid pixels was affected. Answers come from the trained OSCD binary change mask and retain its overlay and provenance. The action rejects semantic growth/loss, area and forecast requests outside that mask's scope.

The offline building-direction experiment uses author-published [CDVQA annotations](https://github.com/YZHJessica/CDVQA/tree/cc5893123dd32326de38745b65d2ffe45055937b) with image pairs retrieved from the processed SECOND archive. The evaluator checks the original question IDs, split, references and image mapping. It excludes names and image hashes used in fitting or selecting the directional checkpoint. The fixed seed selects three examples per increase/decrease and yes/no combination per split, with no image repeated across selected cases. The checkpoint answers using the sign of predicted building gain minus predicted building loss. Exact match is scored separately on each 12-question selection. The always-no control is included. This is a balanced pilot, not an official overall score or an evaluation of unsupported tasks.

From `backend/`:

```powershell
python -m scripts.evaluate_cdvqa_building ../data/benchmarks/cdvqa/building-direction-selection.json ../data/checkpoints/second-building-direction-seed42/model.pt ../data/benchmarks/cdvqa/building-direction-reproduction.json
```
The directional checkpoint answered 6/12 correctly in Test and 6/12 in Test2, tying the always-no baseline in both. The selected tests contain only building increase/decrease questions and are not conclusive evidence of semantic recognition. The benchmark checkpoint remains offline. The native binary question action passed a real Sentinel-2 smoke test and saved the upper-center location answer alongside the associated mask. The benchmark report is in data/benchmarks/cdvqa/building-direction-pilot.json. All 32 backend tests and the frontend production build passed.

### Phase 5 frozen optical encoder comparison

The public PerASCD semantic checkpoint was not used for the comparison because its SECOND training partition can overlap the CDVQA pilot image pool. The new experiment uses official [ImageNet-pretrained torchvision ResNet-18 weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) instead. The input retains date order and uses frozen early feature maps from both dates. A new directional decoder is trained using the exact same 24 fit pairs and six model-selection pairs as the local pixel CNN. The 12 evaluation pairs and fixed CDVQA sample are unchanged. The checkpoints and reports preserve initialization provenance. The two held-out pilots have been examined before, so this is a comparative experiment rather than an independent confirmation.

From `backend/`:

```powershell
python -m scripts.train_directional_change ../data/benchmarks/second-directional ../data/checkpoints/second-building-resnet18-reproduction --epochs 8 --imagenet-checkpoint ../data/checkpoints/resnet18-f37072fd.pth
python -m scripts.evaluate_cdvqa_building ../data/benchmarks/cdvqa/building-direction-selection.json ../data/checkpoints/second-building-resnet18-reproduction/model.pt ../data/benchmarks/cdvqa/building-direction-resnet18-reproduction.json
```

On the same 12 SECOND evaluation pairs, the frozen-encoder model scored 0.281 gain IoU and 0.174 loss IoU (macro 0.228), compared with 0.201, 0.136 and 0.169 for the pixel CNN. On the fixed CDVQA building questions, it scored 9/12 on Test and 9/12 on Test2, compared with 6/12 on each split for both the earlier CNN and the always-no control. The new model remains offline because neither this subset nor the SECOND results establish readiness for native GeoTIFF inputs or other CDVQA question types. The trained checkpoint is under data/checkpoints/second-building-resnet18-seed42/ and the individual CDVQA results are under data/benchmarks/cdvqa/building-direction-resnet18-pilot.json. All 32 backend tests passed.

## Phase 6 — Paired optical and SAR flood segmentation

The experimental workflow uses a nine-band Sentinel-2 tile and a dual-polarization Sentinel-1 tile in the STURM product layout. It aligns radar pixels to the optical grid with nearest-neighbor resampling and requires at least 85% common valid coverage. Separate learned sensor encoders feed a joint decoder. The API verifies the original upload hashes and persists the fused mask and all three checkpoint fingerprints. The upload UI overlays predictions on the optical preview and reports the four sensor comparison counts. Pixels flagged by neither model are counted separately from pixels flagged by both.

The [STURM-Fusion dataset](https://huggingface.co/datasets/taylor-millin-reade/STURM-fusion-24) was used under CC BY 4.0 at revision `8df8637431787b67654aee64f2c3b1438b4fdcb2`. Seed 42 used 20 training pairs from EMSR492 and EMSR292, 10 validation pairs from EMSR279, and 10 test pairs from EMSR554. Validation selected epoch 10 and a probability threshold of 0.65 for fusion. All three models were scored against the same 159,976 valid, labelled pixels on the optical grid.

| Model | Flood IoU | Flood F1 |
|---|---:|---:|
| Sentinel-2 only | 0.503 | 0.669 |
| Sentinel-1 only | 0.217 | 0.357 |
| Sentinel-2 and Sentinel-1 fusion | 0.331 | 0.497 |

Reproduce from the backend directory with the existing multispectral manifest and the two trained single-sensor checkpoints installed.

```powershell
python -m scripts.train_sturm_fusion ../data/benchmarks/sturm-sar-subset ../data/checkpoints/sturm-fusion-cnn-seed42 ../data/checkpoints/sturm-multispectral-cnn-seed42/model.pt ../data/checkpoints/sturm-sar-cnn-seed42/model.pt --epochs 12
```

The output directory must be new. It receives the checkpoint, epoch history and test counts in `metrics.json`, and a copy of the input manifest. The 34-test backend suite includes a multipart upload of a held-out pair through the API, real inference, comparison-count and mask validation, and a check that all three trained executions and the artifact can be retrieved.

Fusion performed below the optical-only model on the sole held-out event. Results are restricted to possible flooding in STURM-style Sentinel products. Confidence is uncalibrated. Built-up mapping, independent sensor transfer, cloud-specific evaluation, and operational use with Cartosat/RISAT remain open.
