import tempfile
import unittest
from pathlib import Path

from brain_tumor_vit.cleanup import cleanup_duplicates, find_duplicate_files
from brain_tumor_vit.config import CleanupConfig


class CleanupTests(unittest.TestCase):
    def test_duplicate_detection_and_removal(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_dir = Path(tmp_dir)
            first = data_dir / "Training" / "glioma" / "one.jpg"
            duplicate = data_dir / "Testing" / "glioma" / "two.jpg"
            unique = data_dir / "Testing" / "glioma" / "three.jpg"
            first.parent.mkdir(parents=True)
            duplicate.parent.mkdir(parents=True)
            first.write_bytes(b"same image bytes")
            duplicate.write_bytes(b"same image bytes")
            unique.write_bytes(b"different image bytes")

            dry_config = CleanupConfig(data_dir=data_dir, dry_run=True)
            groups = find_duplicate_files(dry_config)
            self.assertEqual(len(groups), 1)
            self.assertTrue(duplicate.exists())

            cleanup_duplicates(CleanupConfig(data_dir=data_dir, dry_run=False))
            self.assertTrue(first.exists())
            self.assertFalse(duplicate.exists())
            self.assertTrue(unique.exists())


if __name__ == "__main__":
    unittest.main()

