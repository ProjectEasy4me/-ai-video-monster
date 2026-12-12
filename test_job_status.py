import unittest

from engines.job_status import format_job_status


class JobStatusTests(unittest.TestCase):
    def test_empty_list_has_helpful_message(self):
        self.assertEqual(
            format_job_status([]),
            "Du hast noch keine Videoaufträge.",
        )

    def test_status_and_delivery_are_translated(self):
        text = format_job_status([{
            "id": "1234567890abcdef",
            "status": "completed",
            "delivery_status": "sent",
            "created_at": 0,
        }])
        self.assertIn("1234567890ab", text)
        self.assertIn("Verarbeitung fertig", text)
        self.assertIn("Zugestellt", text)
        self.assertNotIn("completed", text)
        self.assertNotIn("sent", text)

    def test_unknown_values_do_not_crash(self):
        text = format_job_status([{
            "id": "abc",
            "status": "future_state",
            "delivery_status": "future_state",
            "created_at": None,
        }])
        self.assertIn("Unbekannt", text)
        self.assertIn("Zeit unbekannt", text)

    def test_invalid_retry_counters_are_not_displayed(self):
        for attempts, maximum in ((-1, 3), (4, 3), (1, 0), (True, 3), (1, False)):
            with self.subTest(attempts=attempts, maximum=maximum):
                text = format_job_status([{
                    "id": "abcdef123456",
                    "status": "failed",
                    "attempts": attempts,
                    "max_attempts": maximum,
                    "delivery_attempts": attempts,
                    "max_delivery_attempts": maximum,
                }])
                self.assertNotIn("Verarbeitungsversuche:", text)
                self.assertNotIn("Versandversuche:", text)

    def test_processing_error_hides_provider_details(self):
        detail = (
            "RuntimeError: token=secret-value "
            "https://private.example/internal /srv/monster/videos/output.mp4"
        )
        text = format_job_status([{
            "id": "abcdef123456",
            "status": "failed",
            "error": detail,
        }])
        self.assertIn("Fehler: RuntimeError", text)
        self.assertNotIn("secret-value", text)
        self.assertNotIn("private.example", text)
        self.assertNotIn("/srv/monster", text)

    def test_untrusted_error_prefix_is_not_exposed(self):
        text = format_job_status([{
            "id": "abcdef123456",
            "status": "failed",
            "error": "access_token: leaked credential detail",
        }])
        self.assertIn("Fehler: Details ausgeblendet", text)
        self.assertNotIn("access_token", text)
        self.assertNotIn("leaked credential", text)

    def test_unstructured_processing_error_is_hidden(self):
        detail = "provider response body with secret-value"
        text = format_job_status([{
            "id": "abcdef123456",
            "status": "failed",
            "error": detail,
        }])
        self.assertIn("Fehler: Details ausgeblendet", text)
        self.assertNotIn(detail, text)

    def test_delivery_error_hides_provider_details(self):
        text = format_job_status([{
            "id": "abcdef123456",
            "status": "completed",
            "delivery_status": "failed",
            "delivery_error": (
                "BadRequest: token=secret-value "
                "https://private.example/internal"
            ),
        }])
        self.assertIn("Versandfehler: BadRequest", text)
        self.assertNotIn("secret-value", text)
        self.assertNotIn("private.example", text)
        self.assertNotIn("internal", text)

    def test_stale_delivery_status_explains_manual_review_and_duplicate_risk(self):
        text = format_job_status([{
            "id": "abcdef123456",
            "status": "completed",
            "delivery_status": "failed",
            "delivery_error": (
                "DeliveryInterrupted: manuelle Prüfung vor erneutem Senden erforderlich"
            ),
        }])
        self.assertIn("Prüfe zuerst den Chat", text)
        self.assertIn("/retrydelivery AUFTRAGSNUMMER", text)
        self.assertIn("Duplikat möglich", text)

    def test_failed_delivery_shows_owner_scoped_retry_command(self):
        text = format_job_status([{
            "id": "abcdef1234567890abcdef1234567890",
            "status": "completed",
            "delivery_status": "failed",
            "delivery_error": "BadRequest: Telegram rejected the upload",
        }])
        self.assertIn(
            "Versand erneut versuchen: /retrydelivery abcdef123456", text
        )

    def test_invalid_job_id_does_not_show_unusable_retry_command(self):
        text = format_job_status([{
            "id": "not-a-valid-id",
            "status": "completed",
            "delivery_status": "failed",
            "delivery_error": "BadRequest: upload failed",
        }])
        self.assertNotIn("/retrydelivery", text)

    def test_unstructured_delivery_error_is_hidden(self):
        text = format_job_status([{
            "id": "abcdef123456",
            "status": "completed",
            "delivery_status": "failed",
            "delivery_error": "sensitive provider response body",
        }])
        self.assertIn("Versandfehler: Details ausgeblendet", text)
        self.assertNotIn("sensitive provider response body", text)

    def test_invalid_timestamps_do_not_break_status_command(self):
        for timestamp in (True, float("nan"), float("inf"), float("-inf"),
                          10**100, -10**100, "123", object()):
            with self.subTest(timestamp=repr(timestamp)):
                text = format_job_status([{
                    "id": "abcdef123456",
                    "status": "queued",
                    "created_at": timestamp,
                }])
                self.assertIn("Zeit unbekannt", text)
                self.assertIn("Warteschlange", text)


    def test_quarantine_delivery_state_has_clear_label_and_summary_count(self):
        from engines.job_status import DELIVERY_LABELS, format_job_summary

        self.assertEqual(DELIVERY_LABELS["quarantined"], "Quarantäne · manuelle Prüfung")
        summary = format_job_summary({"jobs": {}, "deliveries": {"quarantined": 2}})
        self.assertIn("In Versand-Quarantäne: 2", summary)


if __name__ == "__main__":
    unittest.main()

    def test_quarantine_delivery_state_has_clear_label_and_summary_count(self):
        from engines.job_status import DELIVERY_LABELS, format_job_summary

        self.assertEqual(DELIVERY_LABELS["quarantined"], "Quarantäne · manuelle Prüfung")
        summary = format_job_summary({"jobs": {}, "deliveries": {"quarantined": 2}})
        self.assertIn("In Versand-Quarantäne: 2", summary)
