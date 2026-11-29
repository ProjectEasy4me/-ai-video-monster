import os
import unittest
from unittest.mock import patch

from engines.agnes_engine import generate_video


class AgnesParameterValidationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.environment = patch.dict(
            os.environ,
            {"AGNES_API_KEY": "test-key-not-used"},
        )
        self.environment.start()

    async def asyncTearDown(self):
        self.environment.stop()

    async def test_invalid_aspect_ratio_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Seitenverhältnis"):
            await generate_video(
                "Test prompt",
                "unused.mp4",
                aspect_ratio="4:3",
            )

    async def test_invalid_resolution_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Videoauflösung"):
            await generate_video(
                "Test prompt",
                "unused.mp4",
                size="4K",
            )

    async def test_flash_model_rejects_1080p(self):
        with self.assertRaisesRegex(ValueError, "nur 720P"):
            await generate_video(
                "Test prompt",
                "unused.mp4",
                size="1080P",
            )

    async def test_empty_prompt_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "leer"):
            await generate_video("", "unused.mp4")

    async def test_prompt_over_limit_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "4000 Zeichen"):
            await generate_video("x" * 4001, "unused.mp4")

    async def test_nonpositive_timeout_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Zeitlimit"):
            await generate_video(
                "Test prompt",
                "unused.mp4",
                timeout=0,
            )


if __name__ == "__main__":
    unittest.main()
