import unittest

from engines.user_messages import (\n    format_processing_failure,\n    format_text_to_video_availability,\n)


class UserMessageTests(unittest.TestCase):
    def test_text_to_video_requires_explicit_cost_opt_in(self):
        message = format_text_to_video_availability("configured-key", "")
        self.assertIn("Kostenschutz", message)
        self.assertIn("Ein API-Schlüssel allein reicht nicht", message)

    def test_text_to_video_missing_key_is_reported(self):
        message = format_text_to_video_availability("", "true")
        self.assertIn("nicht eingerichtet", message)

    def test_text_to_video_opt_in_warns_about_provider_fees(self):
        message = format_text_to_video_availability("configured-key", "TRUE")
        self.assertIn("Anbietergebühren können anfallen", message)

    def test_processing_failure_does_not_expose_provider_error_text(self):
        secret = "provider-token-DO-NOT-SHOW"
        message = format_processing_failure(RuntimeError(secret))
        self.assertIn("Dein Video konnte leider nicht verarbeitet werden", message)
        self.assertIn("Fehlerart: RuntimeError", message)
        self.assertNotIn(secret, message)

    def test_processing_failure_does_not_expose_urls_or_response_bodies(self):
        detail = "HTTP 403 https://private.example/api?token=abc response-body"
        message = format_processing_failure(ValueError(detail))
        self.assertIn("Fehlerart: ValueError", message)
        self.assertNotIn("private.example", message)
        self.assertNotIn("token=abc", message)
        self.assertNotIn("response-body", message)


if __name__ == "__main__":
    unittest.main()
