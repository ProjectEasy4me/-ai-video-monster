import unittest

from engines.delivery_worker import _delivery_retry_delay


class DeliveryRetryDelayTests(unittest.TestCase):
    def test_retry_delay_increases_and_is_capped_at_one_minute(self):
        expected = {
            1: 10,
            2: 20,
            3: 30,
            4: 40,
            5: 50,
            6: 60,
            7: 60,
            100: 60,
        }
        for attempts, delay in expected.items():
            with self.subTest(attempts=attempts):
                self.assertEqual(_delivery_retry_delay(attempts), delay)

    def test_retry_attempts_must_be_positive_exact_integers(self):
        for attempts in (0, -1, True, 1.5, "2", None):
            with self.subTest(attempts=attempts):
                with self.assertRaisesRegex(ValueError, "positive ganze Zahl"):
                    _delivery_retry_delay(attempts)


if __name__ == "__main__":
    unittest.main()
