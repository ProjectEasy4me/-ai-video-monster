import tempfile
import unittest
from pathlib import Path

from engines.upload_validation import (
    validate_downloaded_video,
    validate_video_metadata,
    remove_temporary_upload,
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

    def test_accepts_video_mime_type_with_parameters(self):
        validate_video_metadata('video/mp4; codecs="avc1"', 100, 2048)

    def test_rejects_crlf_even_at_mime_header_edges(self):
        for mime_type in ("\\r\\nvideo/mp4", "video/mp4\\r\\n", "\\x7fvideo/mp4"):
            with self.subTest(mime_type=repr(mime_type)):
                with self.assertRaises(ValueError):
                    validate_video_metadata(mime_type, 100, 2048)

    def test_rejects_malformed_video_mime_types(self):
        for mime_type in ("video/", "video/mp4 extra", "video/mp4\\n", "video/ mp4"):
            with self.subTest(mime_type=mime_type):
                with self.assertRaises(ValueError):
                    validate_video_metadata(mime_type, 100, 2048)

    def test_accepts_valid_mime_parameters(self):
        validate_video_metadata('video/mp4; codecs="avc1.640028"; profile=main', 100, 2048)
        validate_video_metadata("video/webm; charset=utf-8", 100, 2048)
        validate_video_metadata("video/mp4; x`name=value", 100, 2048)
        validate_video_metadata('video/mp4; codecs="avc1; profile=main"; profile=main', 100, 2048)

    def test_rejects_malformed_mime_parameters(self):
        for mime_type in (
            "video/mp4;",
            "video/mp4; codecs",
            "video/mp4; =avc1",
            "video/mp4; codecs=",
            'video/mp4; codecs="unterminated',
            "video/mp4; codecs=avc1 extra",
            "video/mp4; codecs=avc1\r\nX-Injected: yes",
            "video/mp4;\n codecs=avc1",
            "video/mp4; codecs=avc1; codecs=vp9",
            "video/mp4; Codecs=avc1; codecs=vp9",
            "video/mp4;\tcodecs=avc1; codecs=vp9",
            "video/mp4; codecs=avc1; codecs=vp9; bad parameter",
        ):
            with self.subTest(mime_type=mime_type):
                with self.assertRaises(ValueError):
                    validate_video_metadata(mime_type, 100, 2048)

    def test_rejects_non_video_metadata(self):
        with self.assertRaises(ValueError):
            validate_video_metadata("application/pdf", 1024, 2048)

    def test_rejects_zero_metadata_size(self):
        with self.assertRaisesRegex(ValueError, "leer"):
            validate_video_metadata("video/mp4", 0, 2048)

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

    def test_safe_cleanup_removes_regular_file_inside_upload_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "upload.mp4"
            path.write_bytes(b"video")
            self.assertTrue(remove_temporary_upload(path, directory))
            self.assertFalse(path.exists())

    def test_safe_cleanup_refuses_files_outside_upload_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "uploads"
            root.mkdir()
            outside = Path(directory) / "outside.mp4"
            outside.write_bytes(b"keep")
            self.assertFalse(remove_temporary_upload(outside, root))
            self.assertTrue(outside.exists())

    def test_safe_cleanup_refuses_symlinked_upload(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "uploads"
            root.mkdir()
            outside = Path(directory) / "outside.mp4"
            link = root / "linked.mp4"
            outside.write_bytes(b"keep")
            try:
                link.symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest("Symlinks are not supported")
            self.assertFalse(remove_temporary_upload(link, root))
            self.assertTrue(link.is_symlink())
            self.assertTrue(outside.exists())

    def test_safe_cleanup_refuses_nested_or_parent_path_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "uploads"
            nested = root / "nested"
            nested.mkdir(parents=True)
            path = nested / "upload.mp4"
            path.write_bytes(b"keep")
            self.assertFalse(remove_temporary_upload(path, root))
            self.assertTrue(path.exists())

    def test_safe_cleanup_refuses_symlinked_upload_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            real = base / "real"
            real.mkdir()
            path = real / "upload.mp4"
            path.write_bytes(b"keep")
            link = base / "linked"
            try:
                link.symlink_to(real, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("Directory symlinks are not supported")
            self.assertFalse(remove_temporary_upload(link / "upload.mp4", link))
            self.assertTrue(path.exists())

    def test_accepts_download_within_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "valid.mp4"
            path.write_bytes(b"x" * 1024)
            validate_downloaded_video(path, 2048)


if __name__ == "__main__":
    unittest.main()
