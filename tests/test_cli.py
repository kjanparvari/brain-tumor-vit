import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from brain_tumor_vit.cli import build_parser, main
from brain_tumor_vit.config import DEFAULT_BATCH_SIZE, DEFAULT_CHECKPOINT


class CliTests(unittest.TestCase):
    def test_train_parser_defaults(self):
        parser = build_parser()
        args = parser.parse_args(["train"])

        self.assertEqual(args.command, "train")
        self.assertEqual(args.batch_size, DEFAULT_BATCH_SIZE)
        self.assertEqual(args.checkpoint, DEFAULT_CHECKPOINT)

    def test_no_data_train_fails_clearly_before_ml_imports(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                exit_code = main(["train", "--data-dir", str(Path(tmp_dir)), "--epochs", "1"])

        self.assertEqual(exit_code, 2)
        self.assertIn("training split", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()

