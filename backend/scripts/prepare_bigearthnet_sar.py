"""Join official BigEarthNet.txt presence questions to local VV/VH inputs."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
import tarfile

import pyarrow as pa
from pyarrow.compute import is_in
import pyarrow.parquet as pq
import rasterio

from app.services.eurosat_adaptation import checksum
from app.services.raster_ingestion import inspect_geotiff

SPLITS = {"train", "validation", "test", "bench"}
COLUMNS = ["ID", "s1_name", "patch_id", "input", "output", "type", "category", "split"]
SAR_ARCHIVE_REVISION = "1ef1c0da4a7559b2c3c0ee2bc861350e72edae29"
SAR_ARCHIVE_REPO = "seosiju/BigEarthNet-S1"
ANNOTATION_SHA256 = "dfef340d6bb5380947fa8ab7567f30288d201079090382498ed7d736dcc28fd6"


def extract_samples(parquet: Path, archive: Path, directory: Path, per_split: int) -> None:
    with tarfile.open(archive, "r:") as source:
        files = {}
        for member in source:
            filename = Path(member.name).name
            stem, _, band = Path(filename).stem.rpartition("_")
            if member.isfile() and filename.endswith(".tif") and band in {"VV", "VH"}:
                files.setdefault(stem, {})[band] = member
        complete = pa.array([name for name, bands in files.items() if set(bands) == {"VV", "VH"}])
        groups = {split: set() for split in sorted(SPLITS)}
        for batch in pq.ParquetFile(parquet).iter_batches(
            batch_size=32768, columns=["s1_name", "split", "type", "category"],
        ):
            matches = batch.filter(is_in(batch.column("s1_name"), value_set=complete))
            for row in matches.to_pylist():
                if row["type"] == "binary" and row["category"] == "presence":
                    groups[row["split"]].add(row["s1_name"])
        rng = Random(42)
        records = []
        directory.mkdir(parents=True, exist_ok=True)
        for split, names in groups.items():
            selection = sorted(rng.sample(sorted(names), min(per_split, len(names))))
            for identifier in selection:
                record = {
                    "s1_name": identifier,
                    "source_archive": f"https://huggingface.co/datasets/{SAR_ARCHIVE_REPO}/resolve/"
                                      f"{SAR_ARCHIVE_REVISION}/{archive.name}",
                }
                for band, member in files[identifier].items():
                    filename = f"{identifier}_{band}.tif"
                    if not 0 < member.size <= 1024 * 1024 or Path(filename).name != filename:
                        raise ValueError("Unexpected band filename or size in the radar archive.")
                    with source.extractfile(member) as data, (directory / filename).open("xb") as destination:
                        destination.write(data.read())
                    record[band] = {"file": filename, "archive_member": member.name}
                records.append(record)
        with (directory / "samples.json").open("x", encoding="utf-8") as output:
            json.dump(records, output, indent=2)


def load_pairs(root: Path) -> dict:
    inputs = json.loads((root / "samples.json").read_text(encoding="utf-8"))
    root = root.resolve(strict=True)
    pairs = {}
    for record in inputs:
        identifier = record["s1_name"]
        if identifier in pairs:
            raise ValueError(f"Duplicate radar patch {identifier}.")
        paths = {}
        for band in ("VV", "VH"):
            member = record[band]
            filename = member["file"]
            path = (root / filename).resolve(strict=True)
            if filename != f"{identifier}_{band}.tif" or path.parent != root:
                raise ValueError("Expected a local band file matching its patch identifier.")
            paths[band] = path
        metadata = {band: inspect_geotiff(path) for band, path in paths.items()}
        vv, vh = metadata["VV"], metadata["VH"]
        if any(len(item["bands"]) != 1 for item in metadata.values()) or any(
            vv[key] != vh[key] for key in ("crs_wkt", "affine", "width", "height")
        ):
            raise ValueError(f"Polarization grids differ for patch {identifier}.")
        with rasterio.open(paths["VV"]) as first, rasterio.open(paths["VH"]) as second:
            if not (first.dataset_mask().astype(bool) & second.dataset_mask().astype(bool)).any():
                raise ValueError(f"Polarizations have no shared valid pixels for {identifier}.")
        pairs[identifier] = {
            "grid": {key: vv[key] for key in ("crs", "affine", "width", "height")},
            "polarizations": {
                band: {**record[band], "sha256": checksum(path)}
                for band, path in paths.items()
            },
            "source_archive": record["source_archive"],
            "source_range_offset": record.get("source_range_offset"),
        }
    return pairs


def prepare(parquet: Path, root: Path, output: Path) -> dict:
    pairs = load_pairs(root)
    annotation_hash = checksum(parquet)
    if annotation_hash != ANNOTATION_SHA256:
        raise ValueError("Annotations do not match the pinned BigEarthNet.txt release.")
    record_count = Counter()
    patch_splits = {}
    rows = []
    wanted = pa.array(list(pairs))
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=16384, columns=COLUMNS):
        matches = batch.filter(is_in(batch.column("s1_name"), value_set=wanted))
        for row in matches.to_pylist():
            identifier, split = row["s1_name"], row["split"]
            if split not in SPLITS:
                raise ValueError(f"Unknown dataset split: {split}.")
            if patch_splits.setdefault(identifier, split) != split:
                raise ValueError(f"Radar patch {identifier} occurs across published splits.")
            target = str(row["output"]).strip().casefold()
            if row["type"] != "binary" or row["category"] != "presence" or target not in {"yes", "no"}:
                continue
            rows.append({
                "annotation_id": row["ID"], "s1_name": identifier, "s2_patch_id": row["patch_id"],
                "split": split, "question": row["input"], "reference_answer": target,
                "annotation_sha256": annotation_hash, **pairs[identifier],
            })
            record_count[split] += 1
    if not rows:
        raise ValueError("No matched binary presence questions were found.")
    with output.open("x", encoding="utf-8") as destination:
        for row in rows:
            destination.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {
        "local_patches": len(pairs), "matched_patches": len(patch_splits),
        "questions": dict(record_count),
        "patches_with_questions": dict(Counter(split for _, split in {(r["s1_name"], r["split"]) for r in rows})),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("radar_directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--per-split", type=int, default=24)
    arguments = parser.parse_args()
    if arguments.per_split < 1:
        parser.error("--per-split must be positive.")
    if arguments.archive is not None:
        if checksum(arguments.annotations) != ANNOTATION_SHA256:
            parser.error("Annotations do not match the pinned BigEarthNet.txt release.")
        extract_samples(arguments.annotations, arguments.archive, arguments.radar_directory, arguments.per_split)
    print(json.dumps(prepare(arguments.annotations, arguments.radar_directory, arguments.output), indent=2))
