import asyncio
import json
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from engines.whisper_cpp import transcribe_whisper_cpp
from engines.speech_alignment import write_word_vtt
from engines import scene_analysis


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg/FFprobe required")
class WhisperCppEndToEndTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="monster-whisper-e2e-")
        self.root = Path(self.temp.name)
        self.video = self.root / "synthetic.mp4"
        subprocess.run([
            shutil.which("ffmpeg"), "-nostdin", "-v", "error", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=320x240:r=25:d=2",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2",
            "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", str(self.video)
        ], check=True, timeout=60)
        self.model = self.root / "tiny.ggml"
        self.model.write_bytes(b"synthetic model placeholder")
        self.cli = self.root / "whisper-cli-stub"
        self.cli.write_text(
            "#!/usr/bin/env python3\n"
            "import json, pathlib, subprocess, sys\n"
            "args=sys.argv; wav=args[args.index('-f')+1]\n"
            "prefix=pathlib.Path(args[args.index('-of')+1])\n"
            "dur=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',wav]))\n"
            "tokens=([{'text':' seam','offsets':{'from':117200,'to':118500}}] if dur>100 else ([{'text':' seam','offsets':{'from':9500,'to':9800}}] if dur>3 else [{'text':' Hello','offsets':{'from':100,'to':350}},{'text':' world!','offsets':{'from':400,'to':800}}]))\n"
            "prefix.with_suffix('.json').write_text(json.dumps({'result':{'language':'en'},'transcription':[{'tokens':tokens}]}))\n"
        )
        self.cli.chmod(0o755)

    async def asyncTearDown(self):
        self.temp.cleanup()

    async def test_ffprobe_requests_attached_picture_disposition(self):
        from engines import whisper_cpp
        original_runner = whisper_cpp._run_native_media_process
        observed = []

        async def inspect_probe(command, **kwargs):
            if Path(command[0]).name == "ffprobe":
                entries = command[command.index("-show_entries") + 1]
                observed.append(entries)
                self.assertIn("stream_disposition=attached_pic", entries)
            return await original_runner(command, **kwargs)

        with patch("engines.whisper_cpp._run_native_media_process", side_effect=inspect_probe):
            result = await transcribe_whisper_cpp(
                self.video, self.model, language="en", executable=str(self.cli),
                cpu_threads=1, timeout_seconds=30,
            )
        self.assertTrue(observed)
        self.assertEqual([word.text for word in result.words], ["Hello", "world!"])

    async def test_missing_container_duration_uses_exact_primary_video_duration(self):
        from engines import whisper_cpp
        original_runner = whisper_cpp._run_native_media_process

        async def without_format_duration(command, **kwargs):
            result = await original_runner(command, **kwargs)
            if Path(command[0]).name == "ffprobe":
                payload = json.loads(result[0].decode("utf-8"))
                payload.pop("format", None)
                result = (json.dumps(payload).encode("utf-8"), *result[1:])
            return result

        with patch("engines.whisper_cpp._run_native_media_process",
                   side_effect=without_format_duration):
            result = await transcribe_whisper_cpp(
                self.video, self.model, language="en", executable=str(self.cli),
                cpu_threads=1, timeout_seconds=30,
            )
        self.assertEqual([word.text for word in result.words], ["Hello", "world!"])

    async def test_real_ffmpeg_input_stub_cli_and_ffprobe_bounded_word_times(self):
        result = await transcribe_whisper_cpp(
            self.video, self.model, language="en", executable=str(self.cli),
            cpu_threads=1, timeout_seconds=30,
        )
        self.assertEqual(result.backend, "whisper.cpp-local")
        self.assertEqual(result.language, "en")
        self.assertEqual([w.text for w in result.words], ["Hello", "world!"])
        probe = subprocess.run([
            shutil.which("ffprobe"), "-v", "error", "-show_entries",
            "format=duration", "-of", "json", str(self.video)
        ], capture_output=True, text=True, check=True, timeout=15)
        duration = float(json.loads(probe.stdout)["format"]["duration"])
        for word in result.words:
            self.assertGreaterEqual(word.start_seconds, 0)
            self.assertGreater(word.end_seconds, word.start_seconds)
            self.assertLessEqual(word.end_seconds, duration + 0.02)


    async def test_chunk_overlap_deduplicates_same_word_and_shifts_global_time(self):
        long_video = self.root / "synthetic-125s.mp4"
        subprocess.run([
            shutil.which("ffmpeg"), "-nostdin", "-v", "error", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=160x90:r=1:d=125",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=125",
            "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", str(long_video)
        ], check=True, timeout=90)
        result = await transcribe_whisper_cpp(
            long_video, self.model, language="en", executable=str(self.cli),
            cpu_threads=1, timeout_seconds=30,
        )
        self.assertEqual([w.text for w in result.words], ["seam"])
        self.assertAlmostEqual(result.words[0].start_seconds, 119.5, delta=0.15)
        self.assertAlmostEqual(result.words[0].end_seconds, 119.8, delta=0.15)

    async def test_distinct_repeated_words_survive_expanded_short_tail_overlap(self):
        long_video = self.root / "distinct-repeats-125s.mp4"
        subprocess.run([
            shutil.which("ffmpeg"), "-nostdin", "-v", "error", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=160x90:r=1:d=125",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=125",
            "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", str(long_video)
        ], check=True, timeout=90)
        self.cli.write_text(
            "#!/usr/bin/env python3\n"
            "import json,pathlib,subprocess,sys\n"
            "a=sys.argv; wav=a[a.index('-f')+1]; p=pathlib.Path(a[a.index('-of')+1])\n"
            "d=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',wav]))\n"
            "t=({'text':' echo','offsets':{'from':117400,'to':117700}} if d>100 else {'text':' echo','offsets':{'from':9800,'to':10100}})\n"
            "p.with_suffix('.json').write_text(json.dumps({'result':{'language':'en'},'transcription':[{'tokens':[t]}]}))\n",
            encoding="utf-8")
        self.cli.chmod(0o755)
        result = await transcribe_whisper_cpp(
            long_video, self.model, language="en", executable=str(self.cli),
            cpu_threads=1, timeout_seconds=30,
        )
        self.assertEqual([word.text for word in result.words], ["echo", "echo"])
        self.assertAlmostEqual(result.words[0].start_seconds, 117.4, delta=0.15)
        self.assertAlmostEqual(result.words[1].start_seconds, 119.8, delta=0.15)

    async def test_short_final_chunk_is_processed_and_global_times_are_shifted(self):
        # 121.5 s shifts the terminal chunk to 106.5 s, retaining 15 s context.
        short_tail = self.root / "short-tail-1215.mp4"
        subprocess.run([
            shutil.which("ffmpeg"), "-nostdin", "-v", "error", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=160x90:r=1:d=121.5",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=121.5",
            "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", str(short_tail)
        ], check=True, timeout=100)
        self.cli.write_text(
            "#!/usr/bin/env python3\n"
            "import json,pathlib,subprocess,sys\n"
            "a=sys.argv; wav=a[a.index('-f')+1]; p=pathlib.Path(a[a.index('-of')+1])\n"
            "d=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',wav]))\n"
            "tok=({'text':' tail','offsets':{'from':1000,'to':1300}} if d<20 else {'text':' start','offsets':{'from':1000,'to':1300}})\n"
            "p.with_suffix('.json').write_text(json.dumps({'transcription':[{'tokens':[tok]}]}))\n",
            encoding="utf-8")
        self.cli.chmod(0o755)
        result = await transcribe_whisper_cpp(
            short_tail, self.model, language="en", executable=str(self.cli),
            cpu_threads=1, timeout_seconds=90,
        )
        self.assertEqual([w.text for w in result.words], ["start", "tail"])
        self.assertAlmostEqual(result.words[-1].start_seconds, 107.5, delta=0.25)
        self.assertLessEqual(result.words[-1].end_seconds, 121.52)

    async def test_audio_longer_than_video_cannot_emit_out_of_picture_captions(self):
        muxed = self.root / "video-shorter-than-audio.mp4"
        subprocess.run([
            shutil.which("ffmpeg"), "-nostdin", "-v", "error", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=160x90:r=10:d=2",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=3",
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264",
            "-pix_fmt", "yuv420p", "-c:a", "aac", str(muxed)
        ], check=True, timeout=90)
        self.cli.write_text(
            "#!/usr/bin/env python3\n"
            "import json,pathlib,subprocess,sys\n"
            "a=sys.argv; wav=a[a.index('-f')+1]; p=pathlib.Path(a[a.index('-of')+1])\n"
            "d=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',wav]))\n"
            "assert d > 2.5, 'expected audio to outlast video stream'\n"
            "p.with_suffix('.json').write_text(json.dumps({'transcription':[{'tokens':[{'text':' late','offsets':{'from':2500,'to':2800}}]}]}))\n",
            encoding="utf-8")
        self.cli.chmod(0o755)
        with self.assertRaisesRegex(ValueError, "Audiodauer|Video"):
            await transcribe_whisper_cpp(
                muxed, self.model, language="en", executable=str(self.cli),
                cpu_threads=1, timeout_seconds=90,
            )

    async def test_multi_chunk_transcript_can_exceed_500_words_with_global_cap(self):
        long_video = self.root / "long-transcript-125s.mp4"
        subprocess.run([
            shutil.which("ffmpeg"), "-nostdin", "-v", "error", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=160x90:r=1:d=125",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=125",
            "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", str(long_video)
        ], check=True, timeout=90)
        self.cli.write_text(
            "#!/usr/bin/env python3\n"
            "import json,pathlib,sys,wave\n"
            "a=sys.argv; wav=a[a.index('-f')+1]; p=pathlib.Path(a[a.index('-of')+1])\n"
            "with wave.open(wav,'rb') as f: duration=f.getnframes()/f.getframerate()\n"
            "count=500 if duration>100 else 100\n"
            "tokens=[{'text':f' word{i:03d}','offsets':{'from':int((0.1+i*0.1)*1000),'to':int((0.15+i*0.1)*1000)}} for i in range(count)]\n"
            "p.with_suffix('.json').write_text(json.dumps({'transcription':[{'tokens':tokens}]}))\n",
            encoding="utf-8")
        self.cli.chmod(0o755)
        result = await transcribe_whisper_cpp(
            long_video, self.model, language="en", executable=str(self.cli),
            cpu_threads=1, timeout_seconds=90,
        )
        self.assertEqual(len(result.words), 600)
        self.assertEqual(result.words[0].text, "word000")
        self.assertEqual(result.words[-1].text, "word099")
        captions = self.root / "long-transcript.vtt"
        write_word_vtt(result.words, captions)
        self.assertEqual(captions.read_text(encoding="utf-8").count(" --> "), 600)

    async def test_chunking_uses_decoded_audio_duration_not_container_tail(self):
        # A 3 s video with only 2 s of audio must not schedule an empty tail
        # chunk based on container duration or emit timestamps past audio.
        muxed = self.root / "video-longer-than-audio.mp4"
        subprocess.run([
            shutil.which("ffmpeg"), "-nostdin", "-v", "error", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=160x90:r=10:d=3",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=2",
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264",
            "-pix_fmt", "yuv420p", "-c:a", "aac", str(muxed)
        ], check=True, timeout=90)
        self.cli.write_text(
            "#!/usr/bin/env python3\n"
            "import json,pathlib,subprocess,sys\n"
            "a=sys.argv; wav=a[a.index('-f')+1]; p=pathlib.Path(a[a.index('-of')+1])\n"
            "d=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',wav]))\n"
            "assert d < 2.2, 'expected decoded audio shorter than video container'\n"
            "p.with_suffix('.json').write_text(json.dumps({'transcription':[{'tokens':[{'text':' audio','offsets':{'from':100,'to':400}}]}]}))\n",
            encoding="utf-8")
        self.cli.chmod(0o755)
        result = await transcribe_whisper_cpp(
            muxed, self.model, language="en", executable=str(self.cli),
            cpu_threads=1, timeout_seconds=90,
        )
        self.assertEqual([word.text for word in result.words], ["audio"])
        self.assertLessEqual(result.words[-1].end_seconds, 2.05)

    async def test_chunk_planner_guarantees_contiguous_coverage_and_context(self):
        from engines.whisper_cpp import _plan_chunk_starts
        for duration in (121.5, 250.0, 254.0, 257.0, 600.0):
            starts = _plan_chunk_starts(duration)
            self.assertEqual(starts[0], 0.0)
            for left, right in zip(starts, starts[1:]):
                self.assertGreater(right, left)
                self.assertLessEqual(right, left + 120.0)
            self.assertGreaterEqual(duration - starts[-1], 15.0 - 1e-9)
            self.assertLessEqual(duration - starts[-1], 120.0)
        # Verify the 254 s edge case keeps a deliberate overlap and 18 s tail.
        starts = _plan_chunk_starts(254.0)
        self.assertLessEqual(starts[-1], starts[-2] + 120.0)
        self.assertAlmostEqual(starts[-1], 236.0)
        self.assertAlmostEqual(254.0 - starts[-1], 18.0)

    async def test_cancel_during_inference_reaps_cli_and_removes_temp_workspace(self):
        import os
        marker = self.root / "inference-started"
        self.cli.write_text(
            "#!/usr/bin/env python3\n"
            "import os,pathlib,time\n"
            "pathlib.Path(os.environ['WHISPER_CANCEL_MARKER']).write_text('started')\n"
            "time.sleep(60)\n",
            encoding="utf-8")
        self.cli.chmod(0o755)
        before = set(Path(tempfile.gettempdir()).glob("monster-whisper-cpp-*"))
        with patch.dict(os.environ, {"WHISPER_CANCEL_MARKER": str(marker)}):
            task = asyncio.create_task(transcribe_whisper_cpp(
                self.video, self.model, language="en", executable=str(self.cli),
                cpu_threads=1, timeout_seconds=30,
            ))
            for _ in range(300):
                if marker.exists():
                    break
                await asyncio.sleep(0.05)
            self.assertTrue(marker.exists(), "CLI never reached inference stage")
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        after = set(Path(tempfile.gettempdir()).glob("monster-whisper-cpp-*"))
        self.assertEqual(after - before, set(), "Temporary inference directory leaked on cancellation")

    async def test_adjacent_repeated_words_survive_chunk_overlap_deduplication(self):
        long_video = self.root / "repeated-125s.mp4"
        subprocess.run([
            shutil.which("ffmpeg"), "-nostdin", "-v", "error", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=160x90:r=1:d=125",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=125",
            "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", str(long_video)
        ], check=True, timeout=90)
        self.cli.write_text(
            "#!/usr/bin/env python3\n"
            "import json,pathlib,subprocess,sys\n"
            "a=sys.argv; wav=a[a.index('-f')+1]; p=pathlib.Path(a[a.index('-of')+1])\n"
            "d=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',wav]))\n"
            "t=([{'text':' go','offsets':{'from':1000,'to':1200}},{'text':' go','offsets':{'from':1300,'to':1500}},{'text':' café','offsets':{'from':111500,'to':111800}}] if d>100 else [{'text':' cafe\\u0301','offsets':{'from':1500,'to':1800}}])\n"
            "if d>100:t.append({'text':' seam','offsets':{'from':119500,'to':119800}})\n"
            "else:t.append({'text':' seam','offsets':{'from':9500,'to':9800}})\n"
            "p.with_suffix('.json').write_text(json.dumps({'result':{'language':'en'},'transcription':[{'tokens':t}]}))\n",
            encoding="utf-8")
        self.cli.chmod(0o755)
        result = await transcribe_whisper_cpp(
            long_video, self.model, language="en", executable=str(self.cli),
            cpu_threads=1, timeout_seconds=30,
        )
        self.assertEqual([word.text for word in result.words], ["go", "go", "café", "seam"])
        self.assertEqual(sum(word.text.casefold() == "café" for word in result.words), 1)
        self.assertAlmostEqual(result.words[2].start_seconds, 111.5, delta=0.15)
        self.assertAlmostEqual(result.words[-1].start_seconds, 119.5, delta=0.15)

    async def test_local_word_alignment_flows_into_real_tiktok_karaoke_render(self):
        # End-to-end seam: FFmpeg source -> whisper.cpp-compatible local CLI
        # JSON -> word-level WebVTT -> actual TikTok renderer + FFprobe.
        aligned = await transcribe_whisper_cpp(
            self.video, self.model, language="en", executable=str(self.cli),
            cpu_threads=1, timeout_seconds=30,
        )
        captions = self.root / "recognized-words.vtt"
        write_word_vtt(aligned.words, captions)
        plan = scene_analysis.build_tiktok_cut_plan(
            scene_analysis.build_scene_segments(2.0, []),
            max_scenes=1, target_duration_seconds=5.0, resolution="720p",
        )
        output = self.root / "aligned-tiktok.mp4"
        rendered = await scene_analysis.export_tiktok_video(
            self.video, plan, output, subtitle_path=captions,
            subtitle_format="vtt", subtitle_language="en",
            subtitle_animation="word-pop", karaoke=True,
        )
        self.assertTrue(output.is_file())
        self.assertEqual((rendered["width"], rendered["height"]), (720, 1280))
        metadata = await scene_analysis.probe_video(output)
        self.assertEqual(
            len([s for s in metadata["streams"] if s.get("codec_type") == "video"]), 1
        )
        self.assertFalse(list(self.root.glob("*.subtitles.ass")))

    async def test_rejects_token_times_beyond_ffprobe_duration(self):
        script = self.cli.read_text(encoding="utf-8").replace("'to':800", "'to':9000")
        self.cli.write_text(script, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "außerhalb"):
            await transcribe_whisper_cpp(
                self.video, self.model, language="en", executable=str(self.cli),
                cpu_threads=1, timeout_seconds=30,
            )

    async def test_missing_cli_fails_closed_without_network_or_model_download(self):
        with self.assertRaisesRegex(RuntimeError, "CLI fehlt"):
            await transcribe_whisper_cpp(
                self.video, self.model, language="en",
                executable=str(self.root / "missing-whisper-cli"),
            )

    async def test_invalid_ggml_model_rejected_before_process_launch(self):
        invalid = self.root / "missing.ggml"
        with self.assertRaisesRegex(ValueError, "GGML-Datei"):
            await transcribe_whisper_cpp(
                self.video, invalid, language="en", executable=str(self.cli),
            )


    async def test_silent_intermediate_chunk_does_not_abort_later_speech(self):
        long_video = self.root / "silent-first-chunk-125s.mp4"
        subprocess.run([
            shutil.which("ffmpeg"), "-nostdin", "-v", "error", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=160x90:r=1:d=125",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=125",
            "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", str(long_video)
        ], check=True, timeout=90)
        self.cli.write_text(
            "#!/usr/bin/env python3\n"
            "import json,pathlib,subprocess,sys\n"
            "a=sys.argv; wav=a[a.index('-f')+1]; p=pathlib.Path(a[a.index('-of')+1])\n"
            "d=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',wav]))\n"
            "tokens=[] if d>100 else [{'text':' later','offsets':{'from':1000,'to':1300}}]\n"
            "p.with_suffix('.json').write_text(json.dumps({'result':{'language':'en'},'transcription':[{'tokens':tokens}]}))\n",
            encoding="utf-8")
        self.cli.chmod(0o755)
        result = await transcribe_whisper_cpp(
            long_video, self.model, language="en", executable=str(self.cli),
            cpu_threads=1, timeout_seconds=90,
        )
        self.assertEqual([word.text for word in result.words], ["later"])
        self.assertGreater(result.words[0].start_seconds, 110.0)
        self.assertLess(result.words[0].start_seconds, 112.0)
        self.assertLessEqual(result.words[0].end_seconds, 125.5)


if __name__ == "__main__":
    unittest.main()
