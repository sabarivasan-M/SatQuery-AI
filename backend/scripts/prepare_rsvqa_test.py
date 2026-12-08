"""Build a verified question-to-image index of the original RSVQA-LR test split."""
import argparse
from hashlib import md5
import json
from pathlib import Path
from zipfile import ZipFile

PUBLISHED_MD5 = {
    "Images_LR.zip": "2329258d74d54600628b8652a0e42672",
    "LR_split_test_images.json": "4a5ae90a5686bbcffd1d7ec06ddbb692",
    "LR_split_test_questions.json": "9bddc53d7399a43378f743ec0ff1f95f",
    "LR_split_test_answers.json": "f925d70eb74bb4094966670cb4c2f840",
}


def prepare(root: Path, output: Path) -> dict:
    for name, expected in PUBLISHED_MD5.items():
        digest = md5(usedforsecurity=False)
        with (root / name).open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"{name} does not match the published Zenodo file checksum.")

    def active(kind: str) -> list[dict]:
        source = root / f"LR_split_test_{kind}.json"
        return [row for row in json.loads(source.read_bytes())[kind] if row.get("active")]

    images = {row["id"] for row in active("images")}
    questions = active("questions")
    answers = {row["id"]: row for row in active("answers")}
    with ZipFile(root / "Images_LR.zip") as archive:
        names = set(archive.namelist())
    if not {f"Images_LR/{image_id}.tif" for image_id in images} <= names:
        raise ValueError("At least one published test image is absent from the archive.")
    records = []
    for question in questions:
        if question["img_id"] not in images:
            raise ValueError("A test question points outside the active test image set.")
        references = [answers[identifier] for identifier in question["answers_ids"]]
        if not references or any(answer["question_id"] != question["id"] for answer in references):
            raise ValueError("A test question refers to missing or mismatched answers.")
        records.append({
            "question_id": question["id"], "question_type": question["type"],
            "question": question["question"], "image_member": f"Images_LR/{question['img_id']}.tif",
            "references": [answer["answer"] for answer in references],
        })
    with output.open("x", encoding="utf-8") as destination:
        for record in records:
            destination.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"test_images": len(images), "test_questions": len(records)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    print(json.dumps(prepare(arguments.dataset, arguments.output)))
