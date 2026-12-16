# Telegram audio layers

AI VIDEO MONSTER accepts up to 12 separate audio files for the local TikTok scene export. Send each file to the bot with a caption describing its role and timeline placement. The caption is a strict list of `name=value` options, not a shell command.

Examples:

- `music start=0 gain=-6 fadein=0.5 fadeout=0.5`
- `voice start=2.5 gain=-2 normalize=true`
- `sfx start=4.2 gain=-8 fadein=0.1`

Supported roles are `music`, `voice`, and `sfx`. Times are seconds relative to the final TikTok timeline; `source` optionally selects an offset within the uploaded audio file, and `duration` optionally caps the selected source interval.

Options:

| Option | Meaning | Default |
|---|---|---|
| `start` | Position on the final timeline | `0` |
| `source` | Start inside the audio file | `0` |
| `duration` | Selected source duration | Remaining source/timeline duration |
| `gain` | Gain in dB, bounded to -60…+12 | `0` |
| `normalize` | Per-layer loudness normalization | `true` |
| `duck` | Duck music while voice-over is present | `true` for music, otherwise `false` |
| `fadein`, `fadeout` | Per-layer transition ramps, in seconds | `0` |

Music is sidechain-compressed against the voice-over bus when ducking is enabled. Overlapping music layers can use complementary fade-out/fade-in ramps to create a crossfade. All tracks are resampled to 48 kHz, aligned to the same output timeline, mixed into one AAC stream, and passed through a peak limiter. The final mix is trimmed to the video timeline.

Audio uploads are limited to 19 MiB each and 12 layers per staged edit. Use `/audio-clear` to remove all staged audio. `/cancel` also removes staged audio layers. Uploads are staged under the existing cleanup lease so abandoned files can be reclaimed safely.
