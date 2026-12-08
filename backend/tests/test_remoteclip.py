from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from app.services.remoteclip import rank_text


class RemoteClipTests(unittest.TestCase):
    def test_missing_checkpoint_fails_before_inference(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            with self.assertRaisesRegex(ValueError, "checkpoint is missing"):
                rank_text(path / "image.png", path / "missing.pt", ["forest", "city"])

    def test_unrecognized_checkpoint_fails_before_loading(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            checkpoint = path / "invalid.pt"
            checkpoint.write_bytes(b"unrecognized checkpoint")
            with self.assertRaisesRegex(ValueError, "pinned RemoteCLIP weights"):
                rank_text(path / "image.png", checkpoint, ["forest", "city"])

    def test_duplicate_candidates_fail_before_loading(self):
        with self.assertRaisesRegex(ValueError, "descriptions must be distinct"):
            rank_text(Path("image.png"), Path("checkpoint.pt"), ["forest", " Forest "])
