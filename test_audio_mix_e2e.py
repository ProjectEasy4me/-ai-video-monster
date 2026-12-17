from __future__ import annotations

import asyncio
import math
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from engines.scene_analysis import export_tiktok_video
from engines.video_engine import probe_video


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"),
                     "FFmpeg/ffprobe are required for audio-mix E2E tests")
class AudioMixE2ETests(unittest.IsolatedAsyncioTestCase):
    async def _run(self, *command: str, timeout: int = 90) -> str:
        process = await asyncio.create_subprocess_exec(
            *command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        _, error = await asyncio.wait_for(process.communicate(), timeout=timeout)
        self.assertEqual(process.returncode, 0, error.decode(errors="replace")[-2000:])
        return error.decode(errors="replace")

    async def _tone(self, path: Path, frequency: int, duration: float) -> None:
        await self._run(
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i",
            f"sine=frequency={frequency}:sample_rate=48000:duration={duration}",
            "-c:a", "pcm_s16le", str(path),
        )

    async def _measure_band(self, path: Path, frequency: int, start: float, end: float) -> float:
        log = await self._run(
            "ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-i", str(path),
            "-vn", "-af",
            f"atrim=start={start}:end={end},bandpass=f={frequency}:width_type=h:width=80,volumedetect",
            "-f", "null", "-",
        )
        match = re.search(r"mean_volume:\s*(-?[0-9.]+) dB", log)
        self.assertIsNotNone(match, log[-1200:])
        return float(match.group(1))

    async def _make_silent_video(
        self, path: Path, duration: float, audio_frequency: int | None = None
    ) -> None:
        command = [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i",
            f"testsrc2=size=320x180:rate=30:duration={duration}",
        ]
        if audio_frequency is None:
            command += ["-an"]
        else:
            command += [
                "-f", "lavfi", "-i",
                f"sine=frequency={audio_frequency}:sample_rate=48000:duration={duration}",
                "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "128k",
            ]
        command += [
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(path),
        ]
        await self._run(*command)

    async def test_music_voiceover_and_sfx_are_timed_mixed_and_music_is_ducked(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "silent.mp4", root / "mixed.mp4"
            music, music_next, voice, sfx = root / "music.wav", root / "music-next.wav", root / "voice.wav", root / "sfx.wav"
            await self._make_silent_video(source, 6, audio_frequency=220)
            await self._tone(music, 440, 6)
            await self._tone(music_next, 660, 3.2)
            await self._tone(voice, 1000, 1.2)
            await self._tone(sfx, 880, 0.5)
            plan = {
                "format": "9:16", "resolution": "720x1280", "fps": 30,
                "target_duration_seconds": 6.0, "scene_count": 1,
                "transition_seconds": 0.0,
                "selections": [{
                    "scene": 1, "source_start_seconds": 0.0,
                    "source_end_seconds": 6.0, "duration_seconds": 6.0,
                    "timeline_start_seconds": 0.0, "timeline_end_seconds": 6.0,
                }],
            }
            result = await export_tiktok_video(
                source, plan, output,
                audio_layers=[
                    {"path": str(music), "role": "music", "start_seconds": 0.0,
                     "duration_seconds": 6.0, "gain_db": -3.0, "normalize": False,
                     "fade_out_seconds": 0.6},
                    {"path": str(music_next), "role": "music", "start_seconds": 2.8,
                     "duration_seconds": 3.2, "gain_db": -3.0, "normalize": False,
                     "fade_in_seconds": 0.6, "fade_out_seconds": 0.4},
                    {"path": str(voice), "role": "voice", "start_seconds": 2.0,
                     "duration_seconds": 1.2, "gain_db": 0.0, "normalize": False},
                    {"path": str(sfx), "role": "sfx", "start_seconds": 4.0,
                     "duration_seconds": 0.5, "gain_db": -3.0, "normalize": False},
                ],
            )
            self.assertTrue(result["success"])
            metadata = await probe_video(output)
            streams = metadata["streams"]
            self.assertEqual(sum(s.get("codec_type") == "video" for s in streams), 1)
            audio = [s for s in streams if s.get("codec_type") == "audio"]
            self.assertEqual(len(audio), 1, "separate layers must be mixed to one delivery track")
            self.assertEqual(audio[0].get("sample_rate"), "48000")
            self.assertLessEqual(abs(float(audio[0]["duration"]) - 6.0), 0.12)

            music_before = await self._measure_band(output, 440, 0.7, 1.7)
            music_during = await self._measure_band(output, 440, 2.3, 2.9)
            music_ending = await self._measure_band(output, 440, 5.55, 5.75)
            source_audio = await self._measure_band(output, 220, 0.7, 1.7)
            next_music_early = await self._measure_band(output, 660, 2.95, 3.10)
            next_music_late = await self._measure_band(output, 660, 3.45, 3.65)
            voice_during = await self._measure_band(output, 1000, 2.3, 2.9)
            sfx_during = await self._measure_band(output, 880, 4.1, 4.4)
            sfx_outside = await self._measure_band(output, 880, 1.0, 1.5)
            self.assertGreater(music_before, -35)
            self.assertGreater(source_audio, -35, "original video audio must remain in the final mix")
            self.assertLess(music_ending, music_before - 3.0, "outgoing music must fade down during its crossfade")
            self.assertGreater(voice_during, -30)
            self.assertGreater(next_music_late, -35)
            self.assertGreater(next_music_late, next_music_early + 3.0)
            self.assertGreater(sfx_during, -35)
            self.assertLess(sfx_outside, -40)
            self.assertGreaterEqual(
                music_before - music_during, 4.0,
                "voice-over must sidechain-duck the music bed",
            )

    async def test_offset_layers_keep_audio_video_end_aligned_over_long_timeline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "long.mp4", root / "long-mix.mp4"
            music, voice, sfx = root / "long-music.wav", root / "late-voice.wav", root / "late-sfx.wav"
            await self._make_silent_video(source, 45)
            await self._tone(music, 220, 45)
            await self._tone(voice, 900, 2.5)
            await self._tone(sfx, 1400, 0.6)
            plan = {
                "format": "9:16", "resolution": "720x1280", "fps": 30,
                "target_duration_seconds": 45.0, "scene_count": 1,
                "transition_seconds": 0.0,
                "selections": [{
                    "scene": 1, "source_start_seconds": 0.0,
                    "source_end_seconds": 45.0, "duration_seconds": 45.0,
                    "timeline_start_seconds": 0.0, "timeline_end_seconds": 45.0,
                }],
            }
            result = await export_tiktok_video(
                source, plan, output,
                audio_layers=[
                    {"path": str(music), "role": "music", "start_seconds": 0.25,
                     "duration_seconds": 44.75, "gain_db": -6.0, "normalize": True},
                    {"path": str(voice), "role": "voice", "start_seconds": 17.25,
                     "duration_seconds": 2.5, "gain_db": -2.0, "normalize": True},
                    {"path": str(sfx), "role": "sfx", "start_seconds": 39.2,
                     "duration_seconds": 0.6, "gain_db": -8.0, "normalize": True},
                ],
            )
            self.assertTrue(result["success"])
            metadata = await probe_video(output)
            video = next(s for s in metadata["streams"] if s.get("codec_type") == "video")
            audio = [s for s in metadata["streams"] if s.get("codec_type") == "audio"]
            self.assertEqual(len(audio), 1)
            video_end = float(video.get("start_time") or 0) + float(video["duration"])
            audio_end = float(audio[0].get("start_time") or 0) + float(audio[0]["duration"])
            self.assertLessEqual(abs(video_end - audio_end), 0.15)
            self.assertLessEqual(abs(result["duration_seconds"] - 45.0), 0.12)

    async def test_audio_layer_validation_rejects_bad_roles_and_non_finite_gain(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "silent.mp4", root / "out.mp4"
            music = root / "music.wav"
            await self._make_silent_video(source, 3)
            await self._tone(music, 440, 3)
            plan = {
                "format": "9:16", "resolution": "720x1280", "fps": 30,
                "target_duration_seconds": 3.0, "scene_count": 1,
                "transition_seconds": 0.0,
                "selections": [{
                    "scene": 1, "source_start_seconds": 0.0,
                    "source_end_seconds": 3.0, "duration_seconds": 3.0,
                    "timeline_start_seconds": 0.0, "timeline_end_seconds": 3.0,
                }],
            }
            for layer in (
                {"path": str(music), "role": "effects", "start_seconds": 0.0},
                {"path": str(music), "role": "music", "start_seconds": 0.0,
                 "gain_db": math.nan},
                {"path": str(music), "role": "music", "start_seconds": 10 ** 10000},
            ):
                with self.subTest(layer=layer):
                    with self.assertRaises(ValueError):
                        await export_tiktok_video(source, plan, output, audio_layers=[layer])


    async def test_twelve_overlapping_tracks_are_peak_limited_to_one_delivery_stream(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "twelve-track.mp4", root / "twelve-track-mix.mp4"
            await self._make_silent_video(source, 4)
            layers = []
            for index in range(12):
                track = root / f"track-{index}.wav"
                await self._tone(track, 260 + index * 55, 4)
                layers.append({
                    "path": str(track), "role": "music", "start_seconds": 0.0,
                    "duration_seconds": 4.0, "gain_db": 12.0,
                    "normalize": False, "ducking": False,
                })
            plan = {
                "format": "9:16", "resolution": "720x1280", "fps": 30,
                "target_duration_seconds": 4.0, "scene_count": 1,
                "transition_seconds": 0.0,
                "selections": [{
                    "scene": 1, "source_start_seconds": 0.0,
                    "source_end_seconds": 4.0, "duration_seconds": 4.0,
                    "timeline_start_seconds": 0.0, "timeline_end_seconds": 4.0,
                }],
            }
            result = await export_tiktok_video(source, plan, output, audio_layers=layers)
            self.assertTrue(result["success"])
            self.assertEqual(result["audio_layers"], 12)
            metadata = await probe_video(output)
            audio_streams = [item for item in metadata["streams"]
                             if item.get("codec_type") == "audio"]
            self.assertEqual(len(audio_streams), 1)
            peak_log = await self._run(
                "ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-i", str(output),
                "-vn", "-af", "volumedetect", "-f", "null", "-",
            )
            peak = re.search(r"max_volume:\s*(-?[0-9.]+) dB", peak_log)
            self.assertIsNotNone(peak, peak_log[-1200:])
            self.assertLessEqual(
                float(peak.group(1)), -0.1,
                "the AAC delivery mix must remain below full scale after twelve hot inputs",
            )

    async def test_empty_and_corrupt_audio_sources_are_rejected_before_render(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "source.mp4", root / "invalid-audio.mp4"
            await self._make_silent_video(source, 3)
            plan = {
                "format": "9:16", "resolution": "720x1280", "fps": 30,
                "target_duration_seconds": 3.0, "scene_count": 1,
                "transition_seconds": 0.0,
                "selections": [{
                    "scene": 1, "source_start_seconds": 0.0,
                    "source_end_seconds": 3.0, "duration_seconds": 3.0,
                    "timeline_start_seconds": 0.0, "timeline_end_seconds": 3.0,
                }],
            }
            for name, payload in (("empty.wav", b""), ("corrupt.wav", b"not-audio")):
                path = root / name
                path.write_bytes(payload)
                with self.subTest(source=name):
                    with self.assertRaises((ValueError, RuntimeError)):
                        await export_tiktok_video(
                            source, plan, output,
                            audio_layers=[{
                                "path": str(path), "role": "music",
                                "start_seconds": 0.0,
                            }],
                        )
                    self.assertFalse(output.exists())

    async def test_long_export_rejects_audio_tail_drift_hidden_by_percentage_tolerance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "source.mp4", root / "drift.mp4"
            source.write_bytes(b"source-placeholder")
            plan = {
                "format": "9:16", "resolution": "720x1280", "fps": 30,
                "target_duration_seconds": 60.0, "scene_count": 1,
                "transition_seconds": 0.0,
                "selections": [{
                    "scene": 1, "source_start_seconds": 0.0,
                    "source_end_seconds": 60.0, "duration_seconds": 60.0,
                    "timeline_start_seconds": 0.0, "timeline_end_seconds": 60.0,
                }],
            }
            source_metadata = {
                "format": {"duration": "60"},
                "streams": [
                    {"codec_type": "video", "duration": "60"},
                    {"codec_type": "audio", "duration": "60"},
                ],
            }
            rendered_metadata = {
                "format": {"duration": "60", "format_name": "mov,mp4,m4a,3gp,3g2,mj2"},
                "streams": [
                    {"codec_type": "video", "width": 720, "height": 1280,
                     "avg_frame_rate": "30/1", "duration": "60"},
                    {"codec_type": "audio", "sample_rate": "48000", "duration": "58.5"},
                ],
            }

            async def fake_render(command, timeout=900):
                Path(command[-1]).write_bytes(b"rendered-placeholder")

            from unittest.mock import patch
            with patch(
                "engines.scene_analysis.probe_video",
                side_effect=[source_metadata, rendered_metadata],
            ), patch(
                "engines.scene_analysis._run_scene_detection",
                side_effect=fake_render,
            ):
                with self.assertRaisesRegex(RuntimeError, "Laufzeit der TikTok-Audiospur"):
                    await export_tiktok_video(source, plan, output)
            self.assertFalse(output.exists())


    async def test_short_music_layer_loops_to_fill_tiktok_timeline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "silent.mp4", root / "looped-mix.mp4"
            music = root / "short-music.wav"
            await self._make_silent_video(source, 4)
            await self._tone(music, 440, 0.8)
            plan = {
                "format": "9:16", "resolution": "720x1280", "fps": 30,
                "target_duration_seconds": 4.0, "scene_count": 1,
                "transition_seconds": 0.0,
                "selections": [{
                    "scene": 1, "source_start_seconds": 0.0,
                    "source_end_seconds": 4.0, "duration_seconds": 4.0,
                    "timeline_start_seconds": 0.0, "timeline_end_seconds": 4.0,
                }],
            }
            result = await export_tiktok_video(
                source, plan, output,
                audio_layers=[{
                    "path": str(music), "role": "music",
                    "start_seconds": 0.0, "duration_seconds": 4.0,
                    "gain_db": -3.0, "normalize": False, "loop": True,
                }],
            )
            self.assertTrue(result["success"])
            metadata = await probe_video(output)
            audio = [stream for stream in metadata["streams"]
                     if stream.get("codec_type") == "audio"]
            self.assertEqual(len(audio), 1)
            self.assertGreater(float(audio[0]["duration"]), 3.8)
            late_audio = await self._run(
                "ffmpeg", "-nostdin", "-hide_banner", "-nostats",
                "-ss", "2.5", "-i", str(output), "-t", "0.5",
                "-vn", "-af", "volumedetect", "-f", "null", "-",
            )
            peak = re.search(r"max_volume:\s*(-?[0-9.]+) dB", late_audio)
            self.assertIsNotNone(peak, late_audio[-1200:])
            self.assertGreater(float(peak.group(1)), -35.0)


    async def test_looping_music_honors_source_and_timeline_offsets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "silent.mp4", root / "offset-loop.mp4"
            music = root / "offset-music.wav"
            await self._make_silent_video(source, 4)
            await self._run(
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono:d=0.2",
                "-f", "lavfi", "-i", "sine=frequency=660:sample_rate=48000:duration=0.6",
                "-filter_complex", "[0:a][1:a]concat=n=2:v=0:a=1[a]",
                "-map", "[a]", "-c:a", "pcm_s16le", str(music),
            )
            plan = {
                "format": "9:16", "resolution": "720x1280", "fps": 30,
                "target_duration_seconds": 4.0, "scene_count": 1,
                "transition_seconds": 0.0,
                "selections": [{
                    "scene": 1, "source_start_seconds": 0.0,
                    "source_end_seconds": 4.0, "duration_seconds": 4.0,
                    "timeline_start_seconds": 0.0, "timeline_end_seconds": 4.0,
                }],
            }
            result = await export_tiktok_video(
                source, plan, output,
                audio_layers=[{
                    "path": str(music), "role": "music",
                    "start_seconds": 0.5, "source_start_seconds": 0.2,
                    "duration_seconds": 3.0, "gain_db": -3.0,
                    "normalize": False, "loop": True,
                    "fade_in_seconds": 0.4, "fade_out_seconds": 0.5,
                }],
            )
            self.assertTrue(result["success"])
            metadata = await probe_video(output)
            audio = [stream for stream in metadata["streams"]
                     if stream.get("codec_type") == "audio"]
            self.assertEqual(len(audio), 1)
            self.assertGreater(float(audio[0]["duration"]), 3.3)
            before_start = await self._measure_band(output, 660, 0.1, 0.3)
            fade_in = await self._measure_band(output, 660, 0.55, 0.65)
            first_loop_tail = await self._measure_band(output, 660, 1.15, 1.25)
            second_loop_head = await self._measure_band(output, 660, 1.35, 1.45)
            second_loop_tail = await self._measure_band(output, 660, 1.95, 2.05)
            active = await self._measure_band(output, 660, 2.2, 2.3)
            fade_out = await self._measure_band(output, 660, 3.2, 3.3)
            after_end = await self._measure_band(output, 660, 3.6, 3.8)

            self.assertLess(before_start, -70.0, "music must respect the timeline offset")
            self.assertLess(first_loop_tail, -70.0, "the next loop must restart at the source beginning")
            self.assertGreater(second_loop_head, -35.0, "the second loop must resume after its source silence")
            self.assertLess(second_loop_tail, -70.0, "the next loop must restart with the source's silent prefix")
            self.assertGreater(
                fade_in, -50.0,
                "source_start_seconds must skip the initial 0.2s of source silence",
            )
            self.assertGreater(active, -35.0, "looped music must remain audible")
            self.assertLess(fade_in, active - 5.0, "fade-in must attenuate the opening")
            self.assertLess(fade_out, active - 3.0, "fade-out must attenuate the ending")
            self.assertLess(after_end, -70.0, "the music layer must stop at its requested duration")


    async def test_looping_music_resamples_44100_source_and_preserves_loop_offsets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "silent.mp4", root / "offset-loop-44100.mp4"
            music = root / "offset-music-44100.wav"
            await self._make_silent_video(source, 4)
            await self._run(
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono:d=0.2",
                "-f", "lavfi", "-i",
                "sine=frequency=660:sample_rate=44100:duration=0.6",
                "-filter_complex", "[0:a][1:a]concat=n=2:v=0:a=1[a]",
                "-map", "[a]", "-c:a", "pcm_s16le", str(music),
            )
            plan = {
                "format": "9:16", "resolution": "720x1280", "fps": 30,
                "target_duration_seconds": 4.0, "scene_count": 1,
                "transition_seconds": 0.0,
                "selections": [{
                    "scene": 1, "source_start_seconds": 0.0,
                    "source_end_seconds": 4.0, "duration_seconds": 4.0,
                    "timeline_start_seconds": 0.0, "timeline_end_seconds": 4.0,
                }],
            }
            result = await export_tiktok_video(
                source, plan, output,
                audio_layers=[{
                    "path": str(music), "role": "music",
                    "start_seconds": 0.5, "source_start_seconds": 0.2,
                    "duration_seconds": 3.0, "gain_db": -3.0,
                    "normalize": False, "loop": True,
                    "fade_in_seconds": 0.4, "fade_out_seconds": 0.5,
                }],
            )
            self.assertTrue(result["success"])
            metadata = await probe_video(output)
            audio = [stream for stream in metadata["streams"]
                     if stream.get("codec_type") == "audio"]
            self.assertEqual(len(audio), 1)
            self.assertEqual(audio[0].get("sample_rate"), "48000")
            self.assertGreater(float(audio[0]["duration"]), 3.3)
            first_loop_tail = await self._measure_band(output, 660, 1.15, 1.25)
            second_loop_head = await self._measure_band(output, 660, 1.35, 1.45)
            self.assertLess(
                first_loop_tail, -70.0,
                "resampling must preserve the repeated source's silent prefix",
            )
            self.assertGreater(
                second_loop_head, -35.0,
                "the resampled second loop must resume after its silent prefix",
            )
            self.assertLessEqual(abs(float(audio[0]["duration"]) - 4.0), 0.12)


if __name__ == "__main__":
    unittest.main()
