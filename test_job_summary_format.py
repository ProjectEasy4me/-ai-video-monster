import unittest

from engines.job_status import format_job_summary


class JobSummaryFormattingTests(unittest.TestCase):
    def test_summary_displays_job_and_delivery_counts(self):
        text = format_job_summary({
            "jobs": {"queued": 2, "processing": 1, "completed": 3,
                     "failed": 4, "cancelled": 5},
            "deliveries": {"pending": 2, "sent": 3, "failed": 1},
        })
        self.assertIn("\n", text)
        self.assertNotIn("\\n", text)
        for expected in (
            "Wartend: 2", "In Bearbeitung: 1", "Fertig verarbeitet: 3",
            "Fehlgeschlagen: 4", "Abgebrochen: 5",
            "Versand ausstehend: 2", "Zugestellt: 3",
            "Versand fehlgeschlagen: 1",
        ):
            self.assertIn(expected, text)

    def test_invalid_counts_are_rendered_as_zero(self):
        text = format_job_summary({
            "jobs": {"queued": True, "failed": -1},
            "deliveries": {"sent": "secret"},
        })
        self.assertIn("Wartend: 0", text)
        self.assertIn("Fehlgeschlagen: 0", text)
        self.assertIn("Zugestellt: 0", text)
        self.assertNotIn("secret", text)


if __name__ == "__main__":
    unittest.main()
