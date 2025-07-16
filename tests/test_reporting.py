import unittest

from brain_tumor_vit.reporting import (
    confusion_matrix_markdown,
    format_markdown_table,
    prediction_markdown,
    prediction_rows_from_scores,
)


class ReportingTests(unittest.TestCase):
    def test_markdown_table_format(self):
        table = format_markdown_table(["A", "B"], [[1, "two"]])

        self.assertEqual(table, "| A | B |\n| --- | --- |\n| 1 | two |")

    def test_confusion_matrix_markdown(self):
        table = confusion_matrix_markdown([[2, 1], [0, 3]], ["glioma", "notumor"])

        self.assertIn("| Actual \\ Predicted | glioma | notumor |", table)
        self.assertIn("| glioma | 2 | 1 |", table)
        self.assertIn("| notumor | 0 | 3 |", table)

    def test_prediction_top_k_from_mocked_logits(self):
        rows = prediction_rows_from_scores(
            [1.0, 3.0, 2.0],
            ["glioma", "pituitary", "notumor"],
            2,
            scores_are_logits=True,
        )

        self.assertEqual([row.class_name for row in rows], ["pituitary", "notumor"])
        self.assertGreater(rows[0].confidence, rows[1].confidence)
        self.assertIn("| 1 | pituitary |", prediction_markdown(rows))


if __name__ == "__main__":
    unittest.main()

