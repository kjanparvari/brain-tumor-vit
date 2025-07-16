import re
import unittest
from pathlib import Path


class ReadmeTests(unittest.TestCase):
    def test_readme_uses_text_and_tables_only_for_results(self):
        readme = Path("README.md").read_text(encoding="utf-8")

        self.assertIsNone(re.search(r"!\[[^\]]*\]\([^)]+\)", readme))
        self.assertIn("| Metric | Value |", readme)
        self.assertNotIn("accuracy.png", readme)
        self.assertNotIn("prediction_result.png", readme)


if __name__ == "__main__":
    unittest.main()

