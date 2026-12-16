from __future__ import annotations
import asyncio, re, shutil, tempfile, unittest, wave
from pathlib import Path
from unittest.mock import patch
from engines import scene_analysis
from engines.ffmpeg_resources import ffmpeg_process_slot
from engines.video_engine import probe_video

@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg/ffprobe required")
class AdversarialAudioMixE2ETests(unittest.IsolatedAsyncioTestCase):
    async def run_cmd(self, *cmd, timeout=120):
        p=await asyncio.create_subprocess_exec(*cmd,stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE)
        _,err=await asyncio.wait_for(p.communicate(),timeout)
        self.assertEqual(p.returncode,0,err.decode(errors="replace")[-2500:])
        return err.decode(errors="replace")
    async def video(self,path,duration):
        await self.run_cmd("ffmpeg","-nostdin","-hide_banner","-loglevel","error","-y","-f","lavfi","-i",f"testsrc2=size=320x180:rate=30:duration={duration}","-an","-c:v","libx264","-preset","ultrafast","-pix_fmt","yuv420p",str(path))
    async def tone(self,path,freq,duration,amp=.7):
        await self.run_cmd("ffmpeg","-nostdin","-hide_banner","-loglevel","error","-y","-f","lavfi","-i",f"sine=frequency={freq}:sample_rate=48000:duration={duration}","-af",f"volume={amp}","-c:a","pcm_s16le",str(path))
    def plan(self,d):
        return {"format":"9:16","resolution":"720x1280","fps":30,"target_duration_seconds":d,"scene_count":1,"transition_seconds":0.0,"selections":[{"scene":1,"source_start_seconds":0.0,"source_end_seconds":d,"duration_seconds":d,"timeline_start_seconds":0.0,"timeline_end_seconds":d}]}

    async def test_twelve_overlapping_hot_layers_are_stereo_and_peak_limited(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); src=root/"src.mp4"; tone=root/"tone.wav"; out=root/"mix.mp4"
            await self.video(src,6); await self.tone(tone,440,6,.85)
            layers=[{"path":str(tone),"role":"sfx","start_seconds":0.0,"duration_seconds":6.0,"gain_db":12.0,"normalize":False,"ducking":False,"fade_in_seconds":.2,"fade_out_seconds":.2} for _ in range(12)]
            result=await scene_analysis.export_tiktok_video(src,self.plan(6),out,audio_layers=layers)
            self.assertTrue(result["success"])
            meta=await probe_video(out); audio=[s for s in meta["streams"] if s.get("codec_type")=="audio"]
            self.assertEqual(len(audio),1); self.assertEqual(audio[0].get("channels"),2,"mix must be stereo for mono inputs")
            measured=await self.run_cmd("ffmpeg","-nostdin","-hide_banner","-nostats","-i",str(out),"-vn","-af","volumedetect","-f","null","-")
            match=re.search(r"max_volume:\s*(-?[0-9.]+) dB",measured)
            self.assertIsNotNone(match,measured[-1500:]); self.assertLessEqual(float(match.group(1)),-.1)

    async def test_loudness_normalization_reduces_large_source_level_difference(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); src=root/"src.mp4"; quiet=root/"quiet.wav"; loud=root/"loud.wav"; out=root/"norm.mp4"
            await self.video(src,4); await self.tone(quiet,440,4,.015); await self.tone(loud,880,4,.75)
            layers=[
                {"path":str(quiet),"role":"sfx","start_seconds":0.0,"duration_seconds":4.0,"normalize":True,"ducking":False},
                {"path":str(loud),"role":"sfx","start_seconds":0.0,"duration_seconds":4.0,"normalize":True,"ducking":False},
            ]
            result=await scene_analysis.export_tiktok_video(src,self.plan(4),out,audio_layers=layers); self.assertTrue(result["success"])
            levels=[]
            for frequency in (440,880):
                report=await self.run_cmd("ffmpeg","-nostdin","-hide_banner","-nostats","-i",str(out),"-vn","-af",f"bandpass=f={frequency}:width_type=h:width=80,volumedetect","-f","null","-")
                match=re.search(r"mean_volume:\s*(-?[0-9.]+) dB",report); self.assertIsNotNone(match,report[-1000:]); levels.append(float(match.group(1)))
            self.assertLess(abs(levels[0]-levels[1]),3.0)

    async def test_empty_and_corrupt_audio_segments_fail_without_publishing(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); src=root/"src.mp4"; empty=root/"empty.wav"; corrupt=root/"broken.wav"
            await self.video(src,3)
            with wave.open(str(empty),"wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(48000); w.writeframes(b"")
            corrupt.write_bytes(b"not-a-valid-wave-file")
            for n,p in enumerate((empty,corrupt)):
                out=root/f"bad-{n}.mp4"
                with self.subTest(path=p.name):
                    with self.assertRaises((ValueError,RuntimeError)):
                        await scene_analysis.export_tiktok_video(src,self.plan(3),out,audio_layers=[{"path":str(p),"role":"sfx","start_seconds":0.0,"ducking":False}])
                    self.assertFalse(out.exists()); self.assertEqual(list(root.glob(f"{out.stem}.*.processing.mp4")),[])

    async def test_real_ffmpeg_cancellation_reaps_child_removes_temp_and_releases_slot(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); src=root/"long.mp4"; tone=root/"tone.wav"; out=root/"result.mp4"
            await self.video(src,60); await self.tone(tone,440,60); out.write_bytes(b"previous-good-output")
            spawned=asyncio.Event(); children=[]; original=asyncio.create_subprocess_exec
            async def capture(*args,**kwargs):
                child=await original(*args,**kwargs)
                if args and str(args[0]).endswith("ffmpeg"): children.append(child); spawned.set()
                return child
            with patch("engines.scene_analysis.asyncio.create_subprocess_exec",side_effect=capture):
                task=asyncio.create_task(scene_analysis.export_tiktok_video(src,self.plan(60),out,audio_layers=[{"path":str(tone),"role":"music","start_seconds":0.0,"duration_seconds":60.0,"normalize":True}]))
                await asyncio.wait_for(spawned.wait(),timeout=15); task.cancel()
                with self.assertRaises(asyncio.CancelledError): await asyncio.wait_for(task,timeout=15)
            self.assertTrue(children); self.assertIsNotNone(children[-1].returncode)
            self.assertEqual(out.read_bytes(),b"previous-good-output"); self.assertEqual(list(root.glob("*.processing.mp4")),[])
            async with ffmpeg_process_slot(): pass

if __name__=="__main__": unittest.main()
