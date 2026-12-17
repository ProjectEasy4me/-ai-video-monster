from __future__ import annotations

import math
import shlex
from typing import Any


def parse_audio_layer_caption(caption: str | None) -> dict[str, Any]:
    """Parse a deliberately small, shell-free caption grammar for staged audio layers."""
    if caption is None:
        tokens: list[str] = []
    elif not isinstance(caption, str):
        raise ValueError("Die Audio-Beschriftung muss Text sein.")
    elif not caption.strip():
        tokens = []
    else:
        try:
            tokens = shlex.split(caption)
        except ValueError as exc:
            raise ValueError("Die Audio-Beschriftung enthält ungültige Anführungszeichen.") from exc

    role = tokens.pop(0).lower() if tokens else "music"
    if role not in ("music", "voice", "sfx"):
        raise ValueError("Die Rolle muss music, voice oder sfx sein.")
    values: dict[str, Any] = {
        "role": role,
        "start_seconds": 0.0,
        "source_start_seconds": 0.0,
        "gain_db": 0.0,
        "normalize": True,
        "ducking": role == "music",
        "fade_in_seconds": 0.0,
        "fade_out_seconds": 0.0,
        "loop": False,
    }
    numeric = {
        "start": "start_seconds",
        "source": "source_start_seconds",
        "duration": "duration_seconds",
        "gain": "gain_db",
        "fadein": "fade_in_seconds",
        "fadeout": "fade_out_seconds",
    }
    boolean = {"normalize": "normalize", "duck": "ducking", "loop": "loop"}
    seen: set[str] = set()
    for token in tokens:
        if "=" not in token:
            raise ValueError("Audio-Optionen müssen als name=wert angegeben werden.")
        key, raw = token.split("=", 1)
        key = key.lower()
        if key in seen:
            raise ValueError(f"Die Audio-Option {key} wurde mehrfach angegeben.")
        seen.add(key)
        if key in numeric:
            try:
                value = float(raw)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Die Audio-Option {key} ist keine Zahl.") from exc
            if not math.isfinite(value):
                raise ValueError(f"Die Audio-Option {key} muss endlich sein.")
            values[numeric[key]] = value
        elif key in boolean:
            if raw.lower() not in ("true", "false"):
                raise ValueError(f"Die Audio-Option {key} muss true oder false sein.")
            values[boolean[key]] = raw.lower() == "true"
        else:
            raise ValueError(f"Unbekannte Audio-Option: {key}.")

    if values["start_seconds"] < 0 or values["source_start_seconds"] < 0:
        raise ValueError("Audio-Startzeiten dürfen nicht negativ sein.")
    if not -60 <= values["gain_db"] <= 12:
        raise ValueError("Audio-Gain muss zwischen -60 und +12 dB liegen.")
    if any(not 0 <= values[name] <= 5 for name in ("fade_in_seconds", "fade_out_seconds")):
        raise ValueError("Audio-Fades müssen zwischen 0 und 5 Sekunden liegen.")
    if role != "music" and values["ducking"]:
        raise ValueError("Nur Musik-Layer können Voice-over-Ducking verwenden.")
    if role != "music" and values["loop"]:
        raise ValueError("Nur Musik-Layer können wiederholt werden.")
    duration = values.get("duration_seconds")
    if duration is not None:
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Die Audio-Laufzeit muss positiv und endlich sein.")
        if values["fade_in_seconds"] + values["fade_out_seconds"] > duration:
            raise ValueError("Die Audio-Fades sind zusammen länger als der Track.")
    return values
