import unittest

from engines.prompt_engine import parse_prompt


class PromptEngineTests(unittest.TestCase):
    def test_sporty_vehicle_prompt_adds_local_color_grading(self):
        result = parse_prompt("BMW M4 GTS aggressiver Look")
        self.assertEqual(result["status"], "ready")
        self.assertIn("Sportlicher Fahrzeug-Farblook", result["recognized"])
        self.assertIn("Sportlicher Fahrzeug-Kontrast", result["recognized"])
        self.assertTrue(any(f.startswith("colorbalance=") for f in result["video_filters"]))
        self.assertFalse(result["unsupported"])

    def test_supercar_edit_is_recognized(self):
        result = parse_prompt("Supercar-Edit")
        self.assertEqual(result["status"], "ready")
        self.assertIn("Sportlicher Fahrzeug-Farblook", result["recognized"])

    def test_existing_black_and_white_prompt_still_works(self):
        result = parse_prompt("Bitte schwarz-weiß machen")
        self.assertEqual(result["status"], "ready")
        self.assertIn("hue=s=0", result["video_filters"])

    def test_real_body_modification_remains_unsupported(self):
        result = parse_prompt("Widebody und Spoiler hinzufügen")
        self.assertEqual(result["status"], "unsupported")
        self.assertIn("Fahrzeugkarosserie per KI verändern", result["unsupported"])


if __name__ == "__main__":
    unittest.main()
