import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

with patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "123456:TEST_TOKEN"}):
    import bot


class FakeMessage:
    def __init__(self):
        self.reply_text = AsyncMock()
        self.status_message = SimpleNamespace(edit_text=AsyncMock())
        self.reply_text.return_value = self.status_message
        self.chat_id = 12345


class SceneAnalysisCommandTests(unittest.IsolatedAsyncioTestCase):
    async def test_requires_a_staged_video(self):
        message = FakeMessage()
        update = SimpleNamespace(effective_message=message)
        context = SimpleNamespace(user_data={}, args=[])

        await bot.analyze_video(update, context)

        message.reply_text.assert_awaited_once()
        self.assertIn("Sende zuerst ein Video", message.reply_text.await_args.args[0])

    async def test_analyzes_staged_video_and_keeps_it_for_editing(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "clip.mp4"
            source.write_bytes(b"fixture")
            timeline = Path(directory) / "tracking_timeline.mp4"
            timeline.write_bytes(b"timeline-preview")
            message = FakeMessage()
            update = SimpleNamespace(effective_message=message)
            context = SimpleNamespace(
                user_data={"video_path": str(source)},
                args=[],
                bot=SimpleNamespace(
                    send_photo=AsyncMock(),
                    send_media_group=AsyncMock(),
                    send_video=AsyncMock(),
                ),
            )
            report = {
                "duration_seconds": 12.5,
                "threshold": 0.3,
                "scene_changes_seconds": [2.0, 7.25],
                "scene_count": 2,
            }
            plan = {
                "format": "9:16",
                "resolution": "1080x1920",
                "fps": 30,
                "target_duration_seconds": 5.0,
                "scene_count": 2,
                "selections": [],
            }
            with patch.object(bot, "analyze_scenes", new=AsyncMock(return_value=report)) as analyze, \
                 patch.object(
                     bot, "create_scene_previews",
                     new=AsyncMock(return_value={
                         "previews": [],
                         "segments": [{"index": 1, "start_seconds": 0.0, "end_seconds": 1.0, "duration_seconds": 1.0}],
                         "tracking_timeline_preview": {"status": "rendered", "path": str(timeline)},
                         "tiktok_plan": plan,
                     }),
                 ) as create_previews, \
                 patch.object(bot, "format_tiktok_cut_plan", return_value="TikTok-Schnittplan"), \
                 patch.object(
                     bot, "export_tiktok_video",
                     new=AsyncMock(return_value={
                         "output_path": str(source), "duration_seconds": 5.0,
                         "width": 1080, "height": 1920, "size_bytes": 1024 * 1024,
                     }),
                 ) as export:
                await bot.analyze_video(update, context)

            analyze.assert_awaited_once_with(source, threshold=0.3, max_scenes=19)
            create_previews.assert_awaited_once()
            message.status_message.edit_text.assert_awaited_once()
            result = message.status_message.edit_text.await_args.args[0]
            self.assertIn("Szenen-Analyse abgeschlossen", result)
            self.assertIn("TikTok-Schnittplan", result)
            self.assertIn("Erkannte Szenen-Segmente", result)
            self.assertIn("weiterhin vorgemerkt", result)
            self.assertEqual(context.user_data["video_path"], str(source))
            context.bot.send_photo.assert_not_awaited()
            context.bot.send_media_group.assert_not_awaited()
            export.assert_awaited_once()
            self.assertEqual(context.bot.send_video.await_count, 2)
            self.assertIn("Zeitliche Tracking-Vorschau", context.bot.send_video.await_args_list[0].kwargs["caption"])

    async def test_accepts_custom_threshold_with_german_decimal_separator(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "clip.mp4"
            source.write_bytes(b"fixture")
            message = FakeMessage()
            update = SimpleNamespace(effective_message=message)
            context = SimpleNamespace(
                user_data={"video_path": str(source)},
                args=["0,45"],
                bot=SimpleNamespace(send_photo=AsyncMock(), send_media_group=AsyncMock(), send_video=AsyncMock()),
            )
            report = {
                "duration_seconds": 1.0,
                "threshold": 0.45,
                "scene_changes_seconds": [],
                "scene_count": 0,
            }
            plan = {
                "format": "9:16", "resolution": "1080x1920", "fps": 30,
                "target_duration_seconds": 1.0, "scene_count": 1, "selections": [],
            }
            with patch.object(bot, "analyze_scenes", new=AsyncMock(return_value=report)) as analyze, \
                 patch.object(
                     bot, "create_scene_previews",
                     new=AsyncMock(return_value={
                         "previews": [],
                         "segments": [{
                             "index": 1, "start_seconds": 0.0,
                             "end_seconds": 1.0, "duration_seconds": 1.0,
                         }],
                         "tiktok_plan": plan,
                     }),
                 ), patch.object(bot, "format_tiktok_cut_plan", return_value="Plan"), \
                 patch.object(
                     bot, "export_tiktok_video",
                     new=AsyncMock(return_value={
                         "output_path": str(source), "duration_seconds": 1.0,
                         "width": 1080, "height": 1920, "size_bytes": 1024,
                     }),
                 ):
                await bot.analyze_video(update, context)
            analyze.assert_awaited_once_with(source, threshold=0.45, max_scenes=19)

    async def test_rejects_invalid_threshold_without_running_analysis(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "clip.mp4"
            source.write_bytes(b"fixture")
            message = FakeMessage()
            update = SimpleNamespace(effective_message=message)
            context = SimpleNamespace(user_data={"video_path": str(source)}, args=["2"])
            with patch.object(bot, "analyze_scenes", new=AsyncMock()) as analyze:
                await bot.analyze_video(update, context)
            analyze.assert_not_awaited()
            self.assertIn("zwischen 0.05 und 0.95", message.reply_text.await_args.args[0])

    async def test_clears_missing_staged_path(self):
        message = FakeMessage()
        update = SimpleNamespace(effective_message=message)
        context = SimpleNamespace(user_data={"video_path": "/missing/clip.mp4"}, args=[])

        await bot.analyze_video(update, context)

        self.assertNotIn("video_path", context.user_data)
        self.assertIn("nicht mehr verfügbar", message.reply_text.await_args.args[0])

    async def test_does_not_expose_ffmpeg_error_details_to_user(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "clip.mp4"
            source.write_bytes(b"fixture")
            message = FakeMessage()
            update = SimpleNamespace(effective_message=message)
            context = SimpleNamespace(user_data={"video_path": str(source)}, args=[])
            with patch.object(
                bot, "analyze_scenes",
                new=AsyncMock(side_effect=RuntimeError("secret ffmpeg stderr")),
            ):
                await bot.analyze_video(update, context)
            response = message.status_message.edit_text.await_args.args[0]
            self.assertIn("konnte nicht vollständig abgeschlossen werden", response)
            self.assertNotIn("secret ffmpeg stderr", response)


    async def test_sends_preview_batches_with_telegram_valid_media_group_sizes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "clip.mp4"
            source.write_bytes(b"fixture")
            previews = []
            for index in range(11):
                preview = root / f"scene_{index:02d}.jpg"
                preview.write_bytes(b"jpeg")
                previews.append(str(preview))

            message = FakeMessage()
            update = SimpleNamespace(effective_message=message)
            context = SimpleNamespace(
                user_data={"video_path": str(source)},
                args=[],
                bot=SimpleNamespace(
                    send_photo=AsyncMock(),
                    send_media_group=AsyncMock(),
                    send_video=AsyncMock(),
                ),
            )
            report = {
                "duration_seconds": 20.0,
                "threshold": 0.3,
                "scene_changes_seconds": [],
                "scene_count": 0,
            }
            plan = {
                "format": "9:16",
                "resolution": "1080x1920",
                "fps": 30,
                "target_duration_seconds": 1.5,
                "scene_count": 1,
                "selections": [],
            }
            with patch.object(
                bot, "analyze_scenes", new=AsyncMock(return_value=report)
            ), patch.object(
                bot, "create_scene_previews",
                new=AsyncMock(return_value={"previews": previews, "segments": [{"index": 1, "start_seconds": 0.0, "end_seconds": 20.0, "duration_seconds": 20.0}], "tiktok_plan": plan}),
            ), patch.object(
                bot, "format_tiktok_cut_plan", return_value="TikTok-Schnittplan"
            ), patch.object(
                bot, "export_tiktok_video",
                new=AsyncMock(return_value={
                    "output_path": str(source), "duration_seconds": 1.5,
                    "width": 1080, "height": 1920, "size_bytes": 1024,
                }),
            ):
                await bot.analyze_video(update, context)

            context.bot.send_media_group.assert_awaited_once()
            media = context.bot.send_media_group.await_args.kwargs["media"]
            self.assertEqual(len(media), 10)
            context.bot.send_photo.assert_awaited_once()
            self.assertEqual(context.bot.send_photo.await_args.kwargs["chat_id"], 12345)
            self.assertEqual(context.user_data["video_path"], str(source))
            context.bot.send_video.assert_awaited_once()


    async def test_reports_render_failure_without_losing_scene_analysis(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "clip.mp4"
            source.write_bytes(b"fixture")
            message = FakeMessage()
            update = SimpleNamespace(effective_message=message)
            context = SimpleNamespace(
                user_data={"video_path": str(source)},
                args=[],
                bot=SimpleNamespace(
                    send_photo=AsyncMock(),
                    send_media_group=AsyncMock(),
                    send_video=AsyncMock(),
                ),
            )
            report = {
                "duration_seconds": 4.0, "threshold": 0.3,
                "scene_changes_seconds": [], "scene_count": 0,
            }
            plan = {
                "format": "9:16", "resolution": "1080x1920", "fps": 30,
                "target_duration_seconds": 1.5, "scene_count": 1, "selections": [],
            }
            with patch.object(
                bot, "analyze_scenes", new=AsyncMock(return_value=report)
            ), patch.object(
                bot, "create_scene_previews",
                new=AsyncMock(return_value={
                    "previews": [], "segments": [{
                        "index": 1, "start_seconds": 0.0,
                        "end_seconds": 4.0, "duration_seconds": 4.0,
                    }], "tiktok_plan": plan,
                }),
            ), patch.object(
                bot, "format_tiktok_cut_plan", return_value="Schnittplan"
            ), patch.object(
                bot, "export_tiktok_video",
                new=AsyncMock(side_effect=RuntimeError("encoder failed")),
            ):
                await bot.analyze_video(update, context)

            self.assertIn("Szenen-Analyse abgeschlossen",
                          message.status_message.edit_text.await_args.args[0])
            self.assertIn("Rendering oder der Versand ist fehlgeschlagen",
                          message.reply_text.await_args.args[0])
            self.assertEqual(context.user_data["video_path"], str(source))
            context.bot.send_video.assert_not_awaited()


    async def test_forwards_duration_scene_count_and_resolution_options(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "clip.mp4"
            source.write_bytes(b"fixture")
            message = FakeMessage()
            update = SimpleNamespace(effective_message=message)
            context = SimpleNamespace(
                user_data={"video_path": str(source)},
                args=["0.4", "35", "5", "720p"],
                bot=SimpleNamespace(
                    send_photo=AsyncMock(), send_media_group=AsyncMock(),
                    send_video=AsyncMock(),
                ),
            )
            plan = {
                "format": "9:16", "resolution": "720x1280", "fps": 30,
                "target_duration_seconds": 5.0, "scene_count": 1, "selections": [],
            }
            with patch.object(
                bot, "analyze_scenes", new=AsyncMock(return_value={
                    "duration_seconds": 10.0, "threshold": 0.4,
                    "scene_changes_seconds": [], "scene_count": 0,
                }),
            ), patch.object(
                bot, "create_scene_previews",
                new=AsyncMock(return_value={"previews": [], "segments": [{
                    "index": 1, "start_seconds": 0.0, "end_seconds": 10.0,
                    "duration_seconds": 10.0,
                }], "tiktok_plan": plan}),
            ) as previews, patch.object(
                bot, "format_tiktok_cut_plan", return_value="Plan"
            ), patch.object(
                bot, "export_tiktok_video", new=AsyncMock(return_value={
                    "output_path": str(source), "duration_seconds": 5.0,
                    "width": 720, "height": 1280, "size_bytes": 1000,
                }),
            ):
                await bot.analyze_video(update, context)

            previews.assert_awaited_once()
            kwargs = previews.await_args.kwargs
            self.assertEqual(kwargs["target_duration_seconds"], 35.0)
            self.assertEqual(kwargs["max_plan_scenes"], 5)
            self.assertEqual(kwargs["resolution"], "720p")
            self.assertIn("720×1280", context.bot.send_video.await_args.kwargs["caption"])

    async def test_rejects_invalid_duration_scene_count_and_resolution(self):
        invalid_args = [
            ["0.3", "4"],
            ["0.3", "61"],
            ["0.3", "20", "11"],
            ["0.3", "20", "5", "4k"],
        ]
        for args in invalid_args:
            with self.subTest(args=args), tempfile.TemporaryDirectory() as directory:
                source = Path(directory) / "clip.mp4"
                source.write_bytes(b"fixture")
                message = FakeMessage()
                update = SimpleNamespace(effective_message=message)
                context = SimpleNamespace(user_data={"video_path": str(source)}, args=args)
                with patch.object(bot, "analyze_scenes", new=AsyncMock()) as analyze:
                    await bot.analyze_video(update, context)
                analyze.assert_not_awaited()
                self.assertTrue(message.reply_text.await_args.args[0])


if __name__ == "__main__":
    unittest.main()
