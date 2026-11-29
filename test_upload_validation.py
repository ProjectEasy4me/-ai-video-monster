import tempfile
import unittest
from pathlib import Path

from engines.upload_validation import (
    validate_downloaded_video,
    validate_video_metadata,
)


class VideoUploadValidationTests(unittest.TestCase):
    def test_accepts_video_metadata(self):
        validate_video_metadata("video/mp4", 1024, 2048)

    def test_rejects_non_string_or_blank_mime_metadata(self):
        for mime_type in (None, "", "   ", 123, b"video/mp4", True):
            with self.subTest(mime_type=mime_type):
                with self.assertRaises(ValueError):
                    validate_video_metadata(mime_type, 100, 2048)

    def test_accepts_mime_type_with_surrounding_whitespace(self):
        validate_video_metadata("  VIDEO/MP4  ", 100, 2048)

    def test_rejects_non_video_metadata(self):
        with self.assertRaises(ValueError):
            validate_video_metadata("application/pdf", 1024, 2048)

    def test_rejects_oversized_metadata(self):
        with self.assertRaises(ValueError):
            validate_video_metadata("video/mp4", 2049, 2048)

    def test_rejects_negative_metadata_size(self):
        with self.assertRaises(ValueError):
            validate_video_metadata("video/mp4", -1, 2048)

    def test_rejects_invalid_size_limit(self):
        with self.assertRaises(ValueError):
            validate_video_metadata("video/mp4", 100, 0)
        with self.assertRaises(ValueError):
            validate_downloaded_video("unused.mp4", -1)

    def test_rejects_empty_download(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.mp4"
            path.touch()
            with self.assertRaises(ValueError):
                validate_downloaded_video(path, 2048)

    def test_rejects_download_larger_than_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "large.mp4"
            path.write_bytes(b"x" * 2049)
            with self.assertRaises(ValueError):
                validate_downloaded_video(path, 2048)

    def test_rejects_symlinked_download(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "target.mp4"
            link = root / "linked.mp4"
            target.write_bytes(b"video")
            try:
                link.symlink_to(target)
            except (OSError, NotImplementedError):
                self.skipTest("Symlinks are not supported")
            with self.assertRaisesRegex(ValueError, "reguläre"):
                validate_downloaded_video(link, 2048)

    def test_rejects_directory_as_download(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "reguläre"):
                validate_downloaded_video(directory, 2048)

    def test_accepts_download_within_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "valid.mp4"
            path.write_bytes(b"x" * 1024)
            validate_downloaded_video(path, 2048)


if __name__ == "__main__":
    unittest.main()
