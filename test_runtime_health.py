import unittest

from engines.runtime_health import format_runtime_health


class RuntimeHealthTests(unittest.TestCase):
    def test_all_components_healthy(self):
        text = format_runtime_health(
            database_ok=True,
            processing_worker=True,
            delivery_worker=True,
            maintenance_task=True,
            free_bytes=5 * 1024 ** 3,
        )
        self.assertIn("Gesamtstatus: 🟢 Betriebsbereit", text)
        self.assertIn("Freier Speicher: 5.0 GB", text)

    def test_inactive_component_marks_attention_needed(self):
        text = format_runtime_health(
            database_ok=True,
            processing_worker=False,
            delivery_worker=True,
            maintenance_task=True,
            free_bytes=2 * 1024 ** 3,
        )
        self.assertIn("Video-Worker: 🔴 Nicht aktiv", text)
        self.assertIn("Gesamtstatus: 🟠 Prüfung nötig", text)

    def test_low_disk_space_warns(self):
        text = format_runtime_health(
            database_ok=True,
            processing_worker=True,
            delivery_worker=True,
            maintenance_task=True,
            free_bytes=512 * 1024 ** 2,
        )
        self.assertIn("Weniger als 1 GB", text)

    def test_invalid_disk_value_is_hidden(self):
        text = format_runtime_health(
            database_ok=True,
            processing_worker=True,
            delivery_worker=True,
            maintenance_task=True,
            free_bytes=True,
        )
        self.assertIn("Freier Speicher: Unbekannt", text)


if __name__ == "__main__":
    unittest.main()
