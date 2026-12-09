import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
import torch

from app.db.migrations import migrate_database
from app.db.models import ModelRegistryEntry
from app.services.adaptation_manifest import prepare_manifest
from app.services.adapter_registry import resolve_scene_classifier_adapter
from app.services.domain_adaptation import (
    adapt_grounding_reranker,
    adapt_multichannel_classifier,
    adapt_vqa_head,
)


class Phase3CompletionTests(unittest.TestCase):
    def test_manifest_rejects_geographic_overlap_across_splits(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            specs = [
                ("train", "a.png", "red", [77.0, 15.0, 77.1, 15.1]),
                ("validation", "b.png", "green", [78.0, 16.0, 78.1, 16.1]),
                ("test", "c.png", "blue", [79.0, 17.0, 79.1, 17.1]),
            ]
            for split, name, color, bbox in specs:
                Image.new("RGB", (8, 8), color).save(root / name)
                rows.append({
                    "split": split, "image": name, "caption": color, "scene_id": f"scene-{split}",
                    "source": "unit-test", "license": "MIT", "bbox": bbox, "modality": "optical",
                })
            index = root / "index.jsonl"
            out = root / "manifest.jsonl"
            index.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            counts = prepare_manifest(index, root, out)
            self.assertEqual(counts, {"train": 1, "validation": 1, "test": 1})

            # Overlapping test bbox with train bbox must be rejected.
            rows[2]["bbox"] = [77.05, 15.05, 77.15, 15.15]
            index.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            bad_out = root / "bad.jsonl"
            with self.assertRaisesRegex(ValueError, "overlaps geographically"):
                prepare_manifest(index, root, bad_out)
            self.assertFalse(bad_out.exists())

    def test_registry_driven_scene_adapter_and_prompt_resolution(self):
        with TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp)
            adapter_dir = ckpt_dir / "custom-adapter-v1"
            adapter_dir.mkdir()
            prompts = ("a scene of forest", "a scene of water")
            torch.save({"state_dict": {}, "prompts": prompts, "rank": 8}, adapter_dir / "adapter.pt")

            engine = create_engine("sqlite://")
            migrate_database(engine)
            with Session(engine) as db:
                db.add(ModelRegistryEntry(
                    name="CustomSceneAdapter", version="2.0.0", task="scene_classification",
                    input_type="optical RGB", output_type="ranking", capabilities="test",
                    status="available",
                    performance_notes=json.dumps({
                        "adapter_dir": "custom-adapter-v1",
                        "backbone_checkpoint": "RemoteCLIP-ViT-B-32.pt",
                    }),
                ))
                db.commit()

                backbone, adapter, resolved_prompts, meta = resolve_scene_classifier_adapter(db, ckpt_dir)
                self.assertEqual(backbone.name, "RemoteCLIP-ViT-B-32.pt")
                self.assertEqual(adapter, (adapter_dir / "adapter.pt").resolve())
                self.assertEqual(resolved_prompts, list(prompts))
                self.assertEqual(meta["registry_name"], "CustomSceneAdapter")

                # Custom prompts fall back to zero-shot RemoteCLIP (adapter_path=None)
                _, custom_adapter, custom_prompts, _ = resolve_scene_classifier_adapter(
                    db, ckpt_dir, candidate_prompts=["urban area", "cropland"],
                )
                self.assertIsNone(custom_adapter)
                self.assertEqual(custom_prompts, ["urban area", "cropland"])
            engine.dispose()

    def test_non_rgb_sar_multispectral_vqa_and_grounding_adaptation(self):
        rng = np.random.default_rng(42)

        def make_mc_split(n: int, channels: int):
            y = np.arange(n) % 2
            x = rng.normal(0, 0.1, (n, channels, 8, 8)).astype(np.float32)
            x[y == 1] += 1.5
            x[y == 0] -= 1.5
            return x, y.astype(np.int64)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            sar_metrics = adapt_multichannel_classifier(
                {"train": make_mc_split(20, 2), "validation": make_mc_split(10, 2), "test": make_mc_split(10, 2)},
                modality="sar", class_names=["background", "flood"], output=root / "sar-adapter", epochs=15,
            )
            self.assertEqual(sar_metrics["in_channels"], 2)
            self.assertGreaterEqual(sar_metrics["adapted_test_accuracy"], 0.9)
            self.assertTrue((root / "sar-adapter" / "adapter.pt").is_file())

            ms_metrics = adapt_multichannel_classifier(
                {"train": make_mc_split(20, 9), "validation": make_mc_split(10, 9), "test": make_mc_split(10, 9)},
                modality="multispectral", class_names=["background", "flood"], output=root / "ms-adapter", epochs=15,
            )
            self.assertEqual(ms_metrics["in_channels"], 9)
            self.assertGreaterEqual(ms_metrics["adapted_test_accuracy"], 0.9)

            def make_vqa_split(n: int):
                y = np.arange(n) % 2
                img = rng.normal(0, 0.1, (n, 16)).astype(np.float32)
                txt = rng.normal(0, 0.1, (n, 16)).astype(np.float32)
                img[y == 1, :4] += 1.5
                txt[y == 1, :4] += 1.5
                return img, txt, y.astype(np.int64)

            vqa_metrics = adapt_vqa_head(
                {"train": make_vqa_split(24), "validation": make_vqa_split(12), "test": make_vqa_split(12)},
                answer_vocab=["no", "yes"], output=root / "vqa-adapter", epochs=20,
            )
            self.assertGreaterEqual(vqa_metrics["adapted_test_accuracy"], 0.9)

            def make_grounding_split(n: int):
                reg = rng.normal(0, 0.05, (n, 4, 16)).astype(np.float32)
                q = np.zeros((n, 16), dtype=np.float32)
                q[:, 0] = 1.0
                target = np.arange(n) % 4
                for i in range(n):
                    # Bias region[target] to require adapter rotation to match query
                    reg[i, target[i], 1] = 2.0
                return reg, q, target.astype(np.int64)

            g_metrics = adapt_grounding_reranker(
                {"train": make_grounding_split(24), "validation": make_grounding_split(12), "test": make_grounding_split(12)},
                output=root / "grounding-adapter", epochs=25,
            )
            self.assertGreater(g_metrics["adapted_test_top1"], g_metrics["baseline_test_top1"])
            self.assertGreaterEqual(g_metrics["adapted_test_top1"], 0.9)
