"""Seed data for the Model Registry (spec §5.C / §19).

TaskRouter/WorkflowPlanner query this table by `task` at run time -- they never
branch on a hardcoded model name.
"""

MODEL_REGISTRY_SEED = [
    {
        "name": "TinyRS Qwen2-VL-2B",
        "version": "cc3c15bb",
        "task": "vqa",
        "input_type": "single optical RGB GeoTIFF / PNG",
        "output_type": "natural-language answer",
        "capabilities": "Trained optical RGB Visual Question Answering (TinyRS checkpoint 9bd7628f).",
        "performance_notes": '{"checkpoint": "tinyrs", "sha256": "9bd7628f6f4f713c80b42ed11cc0ee53a6bac85106d54520b116b784da33bf8d", "modalities": ["optical", "multispectral"], "dispatch": "tinyrs.predict"}',
    },
    {
        "name": "TinyRS Qwen2-VL-2B (Captioning)",
        "version": "cc3c15bb",
        "task": "captioning",
        "input_type": "single optical RGB GeoTIFF / PNG",
        "output_type": "scene-description caption",
        "capabilities": "Trained optical RGB scene captioning.",
        "performance_notes": '{"checkpoint": "tinyrs", "sha256": "9bd7628f6f4f713c80b42ed11cc0ee53a6bac85106d54520b116b784da33bf8d", "modalities": ["optical", "multispectral"], "dispatch": "tinyrs.predict"}',
    },
    {
        "name": "Grounding DINO Tiny",
        "version": "a2bb814d",
        "task": "grounding",
        "input_type": "single optical RGB image + referring expression",
        "output_type": "multi-object bounding boxes in source pixels / GeoJSON",
        "capabilities": "Zero-shot object-level grounding with NMS and tiled mode (checkpoint 1a2412ef).",
        "performance_notes": '{"checkpoint": "grounding-dino-tiny", "sha256": "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3", "modalities": ["optical", "multispectral"], "dispatch": "dino_grounding.detect_region"}',
    },
    {
        "name": "SatQuery OSCD Optical Change CNN",
        "version": "1",
        "task": "change_detection",
        "input_type": "co-registered bi-temporal optical GeoTIFF pair",
        "output_type": "binary change mask, physical area (ha/km2), CDVQA",
        "capabilities": "Trained OSCD binary change CNN + directional building gain/loss & general CDVQA.",
        "performance_notes": '{"checkpoint": "oscd-change-cnn-seed42/model.pt", "modalities": ["optical", "multispectral"], "dispatch": "optical_change.predict"}',
    },
    {
        "name": "SatQuery STURM Optical–SAR Fusion",
        "version": "2",
        "task": "cross_modal",
        "input_type": "co-registered optical/multispectral + SAR GeoTIFF pair",
        "output_type": "fused flood/built-up mask, 4-way sensor comparison, conflict hotspots",
        "capabilities": "Confidence-gated STURM fusion + general Sentinel/Cartosat/RISAT optical-SAR fusion.",
        "performance_notes": '{"checkpoint": "sturm-fusion-gated-seed42/model.pt", "modalities": ["optical", "multispectral", "sar"], "dispatch": "optical_sar_fusion.predict"}',
    },
    {
        "name": "SatQuery Directional Building ResNet-18",
        "version": "1",
        "task": "built_up_classification",
        "input_type": "bi-temporal optical RGB GeoTIFF pair",
        "output_type": "building gain/loss semantic mask + net pixel/area change",
        "capabilities": "Frozen ImageNet ResNet-18 directional building transition decoder.",
        "performance_notes": '{"checkpoint": "second-building-resnet18-seed42/model.pt", "modalities": ["optical", "multispectral"], "dispatch": "directional_change.predict_native_pair"}',
    },
    {
        "name": "SatQuery STURM-SAR Flood CNN",
        "version": "1",
        "task": "sar_water_index",
        "input_type": "single SAR (VV/VH) GeoTIFF",
        "output_type": "flood probability mask + SAR backscatter VQA",
        "capabilities": "Trained STURM-SAR flood CNN + general Lee-filtered SAR backscatter VQA.",
        "performance_notes": '{"checkpoint": "sturm-sar-cnn-seed42/model.pt", "modalities": ["sar"], "dispatch": "sar_flood.predict"}',
    },
    {
        "name": "SatQuery-RemoteCLIP-EuroSAT-Adapter",
        "version": "1.0.0",
        "task": "scene_classification",
        "input_type": "single optical RGB image",
        "output_type": "ranked scene-description probabilities",
        "capabilities": "Rank-8 residual adapter over frozen RemoteCLIP ViT-B/32 embeddings.",
        "performance_notes": '{"adapter_dir": "eurosat-remoteclip-comparison-seed42", "backbone_checkpoint": "RemoteCLIP-ViT-B-32.pt", "modalities": ["optical", "multispectral"]}',
    },
]
