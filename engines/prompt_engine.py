from __future__ import annotations

import re
from typing import Any


def _matches(prompt: str, patterns: tuple[str, ...]) -> bool:
    return any(re.search(pattern, prompt, re.IGNORECASE) for pattern in patterns)


def parse_prompt(prompt: str) -> dict[str, Any]:
    """
    Übersetzt deutsche und englische Bearbeitungswünsche
    in eine sichere Liste fest definierter Video-/Audioeffekte.

    Der Prompt wird niemals direkt an eine Shell oder FFmpeg übergeben.
    """
    text = " ".join(str(prompt or "").strip().lower().split())

    result: dict[str, Any] = {
        "status": "empty",
        "video_filters": [],
        "audio_filters": [],
        "speed": 1.0,
        "trim_start_seconds": 0.0,
        "trim_end_seconds": None,
        "trim_last_seconds": None,
        "remove_audio": False,
        "width": 1080,
        "height": 1920,
        "fit_mode": "crop",
        "pad_color": "black",
        "fps": 30,
        "crf": 19,
        "recognized": [],
        "unsupported": [],
    }

    if not text:
        return result

    video_filters: list[str] = []
    audio_filters: list[str] = []
    recognized: list[str] = []
    unsupported: list[str] = []

    def add_video(name: str, ffmpeg_filter: str) -> None:
        if ffmpeg_filter not in video_filters:
            video_filters.append(ffmpeg_filter)
        if name not in recognized:
            recognized.append(name)

    def add_audio(name: str, ffmpeg_filter: str) -> None:
        if ffmpeg_filter not in audio_filters:
            audio_filters.append(ffmpeg_filter)
        if name not in recognized:
            recognized.append(name)

    # Ausgabeformat: konkrete Seitenverhältnisse vor allgemeinen Formatbegriffen prüfen.
    if _matches(text, (
        r"\b4\s*:\s*5\b",
        r"\b4 zu 5\b",
        r"\binstagram(?:m)?[- ]?feed[- ]?format\b",
    )):
        result["width"], result["height"] = 1080, 1350
        recognized.append("Instagram-Feed 4:5")
    elif _matches(text, (
        r"(?:^|\D)3\s*:\s*4(?:\D|$)",
        r"\b3 zu 4\b",
        r"\bportrait[- ]?feed[- ]?format\b",
    )):
        result["width"], result["height"] = 1080, 1440
        recognized.append("Hochformat 3:4")
    elif _matches(text, (
        r"(?:^|\D)3\s*:\s*2(?:\D|$)",
        r"\b3 zu 2\b",
    )):
        result["width"], result["height"] = 1620, 1080
        recognized.append("Querformat 3:2")
    elif _matches(text, (
        r"(?:^|\D)2\s*:\s*3(?:\D|$)",
        r"\b2 zu 3\b",
    )):
        result["width"], result["height"] = 1080, 1620
        recognized.append("Hochformat 2:3")
    elif _matches(text, (
        r"(?:^|\D)4\s*:\s*3(?:\D|$)",
        r"\b4 zu 3\b",
        r"\bklassisch(?:es|en) querformat\b",
    )):
        result["width"], result["height"] = 1440, 1080
        recognized.append("Querformat 4:3")
    elif _matches(text, (
        r"\bquerformat\b", r"\blandschaftsformat\b",
        r"\blandscape\b", r"\blandscape video\b", r"\blandscape format\b", r"\bwide video\b", r"\bwide format\b",
        r"\bhorizontal(?:es)? video\b", r"\bhorizontal orientation\b", r"\bhorizontal\b", r"\b16\s*:\s*9\b",
        r"\b16:9\b",
    )):
        result["width"], result["height"] = 1920, 1080
        recognized.append("Querformat 16:9")
    elif _matches(text, (
        r"\bquadratisch(?:es)? video\b", r"\bquadratisches format\b",
        r"\bsquare\b", r"\bsquare video\b", r"\bsquare format\b",
        r"\b1\s*:\s*1\b",
    )):
        result["width"], result["height"] = 1080, 1080
        recognized.append("Quadratformat 1:1")
    elif _matches(text, (
        r"\bhochformat\b", r"\bvertikal(?:es)? video\b",
        r"\bvertical\b", r"\bvertical video\b", r"\bvertical format\b", r"\btall video\b", r"\btall format\b",
        r"\bportrait\b", r"\bportrait video\b", r"\bportrait format\b", r"\bvertical orientation\b",
        r"\b9\s*:\s*16\b",
    )):
        result["width"], result["height"] = 1080, 1920
        recognized.append("Hochformat 9:16")

    # Mehrere unterschiedliche Ziel-Seitenverhältnisse sind widersprüchlich.
    aspect_patterns = (
        ("4:5", (r"\b4\s*:\s*5\b", r"\b4 zu 5\b", r"\binstagram(?:m)?[- ]?feed[- ]?format\b")),
        ("3:4", (r"(?:^|\D)3\s*:\s*4(?:\D|$)", r"\b3 zu 4\b", r"\bportrait[- ]?feed[- ]?format\b")),
        ("3:2", (r"(?:^|\D)3\s*:\s*2(?:\D|$)", r"\b3 zu 2\b")),
        ("2:3", (r"(?:^|\D)2\s*:\s*3(?:\D|$)", r"\b2 zu 3\b")),
        ("4:3", (r"(?:^|\D)4\s*:\s*3(?:\D|$)", r"\b4 zu 3\b", r"\bklassisch(?:es|en) querformat\b")),
        ("16:9", (r"\b16\s*:\s*9\b", r"\blandscape\b", r"\blandscape video\b", r"\blandscape format\b", r"\bwide video\b", r"\bwide format\b", r"\bhorizontal\b")),
        ("1:1", (r"\bquadratisch(?:es)? video\b", r"\bquadratisches format\b", r"\bsquare\b", r"\bsquare video\b", r"\bsquare format\b", r"\b1\s*:\s*1\b")),
        ("9:16", (r"\bhochformat\b", r"\bvertikal(?:es)? video\b", r"\bvertical\b", r"\bvertical video\b", r"\bvertical format\b", r"\btall video\b", r"\btall format\b", r"\bvertical orientation\b", r"\bportrait\b(?![- ]?feed)", r"\bportrait video\b", r"\bportrait format\b", r"\b9\s*:\s*16\b")),
    )
    requested_aspects = {
        ratio for ratio, patterns in aspect_patterns if _matches(text, patterns)
    }
    unsupported_aspects = ("21:9", "5:4", "2.35:1", "2.39:1")
    for ratio in unsupported_aspects:
        ratio_pattern = r"\s*:\s*".join(re.escape(part) for part in ratio.split(":"))
        if re.search(r"(?<!\d)" + ratio_pattern + r"(?!\d)", text):
            unsupported.append(
                f"Ausgabe-Seitenverhältnis {ratio} wird derzeit nicht unterstützt"
            )

    # Allgemeine Querformat-Wünsche widersprechen konkreten Hochformat- oder
    # Quadratformaten, auch wenn kein explizites 16:9 genannt wurde.
    generic_landscape_requested = _matches(text, (
        r"\bquerformat\b",
        r"\blandschaftsformat\b",
        r"\bhorizontal(?:es)? video\b",
        r"\bhorizontal\b", r"\bwide video\b", r"\bwide format\b",
        r"\blandscape\b",
    ))
    portrait_or_square_requested = bool(
        requested_aspects.intersection({"4:5", "3:4", "2:3", "1:1", "9:16"})
    )
    if generic_landscape_requested and portrait_or_square_requested:
        requested_aspects.add("allgemeines Querformat")
    if len(requested_aspects) > 1:
        unsupported.append(
            "Mehrere unterschiedliche Ausgabe-Seitenverhältnisse im selben Auftrag sind widersprüchlich"
        )

    # Zielauflösungen werden unten genau einmal zentral ausgewertet.
    unsupported_resolutions = (
        ("1440p", (r"\b1440\s*p\b", r"\b2k\b", r"\bqhd\b")),
        ("4K", (r"\b4\s*k\b", r"\buhd\b", r"\b4k\b")),
        ("8K", (r"\b8\s*k\b", r"\b8k\b")),
    )
    for resolution, patterns in unsupported_resolutions:
        if _matches(text, patterns):
            unsupported.append(
                f"Ausgabe in {resolution} wird derzeit nicht unterstützt; verfügbar sind 720p und 1080p"
            )

    # Ausgabeauflösung: widersprüchliche Qualitätsziele nicht stillschweigend wählen.
    request_720p = _matches(text, (
        r"\b720\s*p\b", r"\bhd ready\b", r"\bhd-qualität\b",
    ))
    request_1080p = _matches(text, (
        r"\b1080\s*p\b", r"\bfull hd\b", r"\bfull-hd\b",
    ))
    if request_720p and request_1080p:
        unsupported.append(
            "Widersprüchliche Ausgabeauflösungen: 720p und 1080p gleichzeitig angefordert"
        )
        recognized.append("Widersprüchliche Ausgabeauflösungen erkannt")
    elif request_720p:
        result["width"] = result["width"] * 2 // 3
        result["height"] = result["height"] * 2 // 3
        recognized.append("720p-Ausgabe")
    elif request_1080p:
        recognized.append("1080p-Ausgabe")

    # Widersprüchliche Fit-/Crop-Anweisungen nicht stillschweigend priorisieren.
    no_crop_requested = _matches(text, (
        r"\bnicht abschneiden\b",
        r"\bvollständig sichtbar\b",
        r"\bvollstaendig sichtbar\b",
        r"\bmit schwarzen balken\b",
        r"\bmit balken einpassen\b",
        r"\bfit (?:the )?entire video\b",
        r"\bno cropping\b",
        r"\bohne cropping\b",
        r"\bletterbox\b",
    ))
    crop_requested = _matches(text, (
        r"\bvideo zuschneiden\b",
        r"\bauf (?:das )?format zuschneiden\b",
        r"\bvideo croppen\b",
        r"\bcrop (?:the )?video\b",
        r"\bfill (?:the )?frame by cropping\b",
    ))
    if no_crop_requested and crop_requested:
        unsupported.append("Widersprüchliche Anweisungen: Video gleichzeitig vollständig einpassen und zuschneiden")
        recognized.append("Widersprüchliche Bildanpassung erkannt")
    elif no_crop_requested:
        result["fit_mode"] = "fit"
        recognized.append("Video vollständig einpassen (ohne Beschnitt)")
    elif crop_requested:
        recognized.append("Video zuschneiden")

    # Cinematic letterbox: feste schwarze Balken oben und unten.
    cinematic_bars_requested = _matches(text, (
        r"\b(?:cinematic|film)\s+(?:black\s+)?bars?\b",
        r"\bblack bars? (?:for|to) (?:a )?cinematic look\b",
        r"\bletterbox(?:ing)?\b",
    ))
    if cinematic_bars_requested:
        add_video("Cinematic Letterbox-Balken", "drawbox=x=0:y=0:w=iw:h=ih*0.10:color=black:t=fill")
        add_video("Cinematic Letterbox-Balken", "drawbox=x=0:y=ih*0.90:w=iw:h=ih*0.10:color=black:t=fill")

    # Farbe der Letterbox-Balken: ausschließlich feste, sichere Presets.
    pad_color_patterns = (
        ("white", (r"\bwei(?:ß|ss)(?:e|en)\b(?=.*\bbalken\b)", r"\bweißer hintergrund\b", r"\bwhite bars?\b")),
        ("gray", (r"\bgrau(?:e|en)\b(?=.*\bbalken\b)", r"\bgrauer hintergrund\b", r"\bgray bars?\b", r"\bgrey bars?\b")),
        ("black", (r"\bschwarz(?:e|en)\b(?=.*\bbalken\b)", r"\bschwarzer hintergrund\b", r"\bblack bars?\b")),
    )
    requested_pad_colors = [
        color for color, patterns in pad_color_patterns
        if _matches(text, patterns)
    ]
    if len(requested_pad_colors) > 1:
        unsupported.append(
            "Widersprüchliche Farben für die Einpassungsbalken"
        )
    elif requested_pad_colors:
        color = requested_pad_colors[0]
        result["pad_color"] = color
        result["fit_mode"] = "fit"
        recognized.append({
            "white": "Einpassung mit weißen Balken",
            "gray": "Einpassung mit grauen Balken",
            "black": "Einpassung mit schwarzen Balken",
        }[color])

    # Qualitätsprofile nutzen ausschließlich feste, geprüfte CRF-Werte.
    quality_profiles = (
        (16, (
            r"\b(?:höchst(?:e|er|en|es)|maximale) qualität\b",
            r"\bbest quality\b",
            r"\bmax(?:imum)? quality\b",
            r"\bsehr hohe qualität\b",
        )),
        (22, (
            r"\bausgewogene qualität\b",
            r"\bbalanced quality\b",
        )),
        (28, (
            r"\b(?:kleinere datei|dateigröße reduzieren|dateigroesse reduzieren)\b",
            r"\b(?:small(?:er)? file|reduce file size|compress video)\b",
        )),
    )
    requested_quality = [
        crf for crf, patterns in quality_profiles
        if _matches(text, patterns)
    ]
    if len(set(requested_quality)) > 1:
        unsupported.append(
            "Mehrere unterschiedliche Qualitätsprofile im selben Auftrag sind widersprüchlich"
        )
        recognized.append("Widersprüchliche Qualitätsprofile erkannt")
    elif requested_quality:
        result["crf"] = requested_quality[0]
        recognized.append(f"Qualitätsprofil CRF {result['crf']}")

    # Ausgabe-Bildrate: nur getestete Standardwerte zulassen.
    fps_matches = list(re.finditer(
        r"\b(\d{1,3})\s*(?:fps|frames\s+per\s+second|bilder\s*(?:pro\s*sekunde|/\s*s))\b"
        r"|\bfps\s*(?:auf\s*)?(\d{1,3})\b",
        text,
    ))
    requested_fps = {
        int(match.group(1) or match.group(2))
        for match in fps_matches
    }
    if len(requested_fps) > 1:
        unsupported.append(
            "Mehrere unterschiedliche Bildraten im selben Auftrag sind widersprüchlich"
        )
    elif requested_fps:
        requested_fps_value = next(iter(requested_fps))
        if requested_fps_value in (24, 30, 60):
            result["fps"] = requested_fps_value
            recognized.append(f"{result['fps']} FPS")
        else:
            unsupported.append(
                "Bildrate wird nur mit 24, 30 oder 60 FPS unterstützt"
            )

    # Rückwärtswiedergabe mit den festen FFmpeg-Filtern für Bild und Ton.
    if _matches(text, (
        r"\b(?:rückwärts|rueckwärts|rueckwaerts|reverse)\b.*\b(?:video|clip|abspielen)\b",
        r"\b(?:video|clip)\b.*\b(?:rückwärts|rueckwärts|rueckwaerts|reverse)\b",
        r"\breverse video\b",
    )):
        add_video("Video rückwärts abspielen", "reverse")
        add_audio("Ton rückwärts abspielen", "areverse")

    # Bilddrehung: vor Skalierung und Zuschnitt anwenden.
    rotate_right = _matches(text, (
        r"\b90\s*(?:grad|°)?\s*(?:(?:nach )?rechts|im uhrzeigersinn)(?: drehen\b)?",
        r"\bim uhrzeigersinn drehen\b",
        r"\bdrehe? (?:das )?video nach rechts\b",
        r"\brotate (?:the )?(?:video )?90(?:\s*(?:degrees?|°))? clockwise\b",
    ))
    rotate_left = _matches(text, (
        r"\b90\s*(?:grad|°)?\s*(?:(?:nach )?links|gegen den uhrzeigersinn)(?: drehen\b)?",
        r"\bgegen den uhrzeigersinn drehen\b",
        r"\bdrehe? (?:das )?video nach links\b",
        r"\brotate (?:the )?(?:video )?90(?:\s*(?:degrees?|°))? counterclockwise\b",
    ))
    rotate_180 = _matches(text, (
        r"\b180\s*(?:grad|°)? drehen\b",
        r"\bum 180\s*(?:grad|°)\b",
        r"\bum 180 grad drehen\b",
        r"\brotate 180\b",
    ))
    requested_rotations = sum((rotate_right, rotate_left, rotate_180))
    if requested_rotations > 1:
        unsupported.append("Mehrere unterschiedliche Bilddrehungen im selben Auftrag sind widersprüchlich")
        recognized.append("Widersprüchliche Bilddrehungen erkannt")
    elif rotate_right:
        add_video("90 Grad nach rechts drehen", "transpose=1")
    elif rotate_left:
        add_video("90 Grad nach links drehen", "transpose=2")
    elif rotate_180:
        add_video("180 Grad drehen", "hflip")
        add_video("180 Grad drehen", "vflip")

    # Schwarz-Weiß: Sättigungswünsche sind damit unvereinbar.
    grayscale_requested = _matches(text, (
        r"\bschwarz[\s-]?weiß\b",
        r"\bschwarz[\s-]?weiss\b",
        r"\bmonochrom\b",
        r"\bblack and white\b",
        r"\bgrayscale\b",
        r"\bs/w\b",
    )) and not _matches(text, (
        r"\b(?:kein(?:e|en)?|nicht|ohne)\s+(?:schwarz[\s-]?weiß|monochrom|black and white|grayscale|s/w)\b",
        r"\b(?:no|not|without)\s+(?:black and white|grayscale|monochrome)\b",
    ))

    # Gegensätzliche Bildkorrekturen erkennen, statt still eine Richtung zu wählen.
    brighter_requested = _matches(text, (
        r"\bheller\b", r"\bmehr helligkeit\b",
        r"\bhelligkeit erhöhen\b", r"\bhelligkeit erhoehen\b",
        r"\bbrighten\b", r"\bbrighter\b",
        r"\b(?:bild|video|aufnahme|clip) aufhellen\b",
        r"\baufhellen\b",
        r"\bmake (?:the )?(?:video|footage|image) brighter\b",
        r"\blighten (?:the )?(?:video|footage|image)\b",
    ))
    darker_requested = _matches(text, (
        r"\bdunkler\b", r"\bweniger helligkeit\b",
        r"\bhelligkeit (?:senken|reduzieren|runtersetzen)\b",
        r"\bbrightness (?:down|lower|decrease)\b",
        r"\bdarken\b", r"\bdarker\b",
        r"\b(?:bild|video|aufnahme|clip) abdunkeln\b",
        r"\babdunkeln\b",
        r"\bmake (?:the )?(?:video|footage|image) darker\b",
        r"\bdim (?:the )?(?:video|footage|image)\b",
    ))
    # Negierte Richtungswörter dürfen keine Korrektur auslösen (z.B. "nicht heller").
    brighter_negated = _matches(text, (
        r"\b(?:nicht|kein(?:e|en)?|ohne)\s+(?:viel\s+)?(?:heller|aufhellen|brighten|brighter)\b",
        r"\b(?:don't|do not|not)\s+(?:make (?:it )?)?(?:brighter|lighter|brighten)\b",
    ))
    darker_negated = _matches(text, (
        r"\b(?:nicht|kein(?:e|en)?|ohne)\s+(?:viel\s+)?(?:dunkler|abdunkeln|darker|darken)\b",
        r"\b(?:don't|do not|not)\s+(?:make (?:it )?)?(?:darker|dim|darken)\b",
    ))
    if brighter_negated:
        brighter_requested = False
    if darker_negated:
        darker_requested = False
    # Explicit brightness percentages map to bounded FFmpeg eq values.
    # FFmpeg's brightness range is normalized around 0; percentages are
    # interpreted conservatively as percentage points / 100.
    brightness_matches = list(re.finditer(
        r"\b(?:helligkeit|brightness)\s*(?:auf|um|=)?\s*([+-]?\d{1,6})\s*%",
        text,
    ))
    brightness_values = {int(match.group(1)) for match in brightness_matches}
    if len(brightness_values) > 1:
        unsupported.append("Mehrere unterschiedliche numerische Helligkeitswerte sind widersprüchlich")
        recognized.append("Widersprüchliche Helligkeitswerte erkannt")
    elif brightness_values:
        value = next(iter(brightness_values))
        if not -50 <= value <= 50:
            unsupported.append("Numerische Helligkeit muss zwischen -50 und +50 Prozent liegen")
        elif brighter_requested and darker_requested:
            unsupported.append("Widersprüchliche Anweisungen zur Helligkeit")
            recognized.append("Widersprüchliche Helligkeitskorrekturen erkannt")
        elif (value == 0 and (brighter_requested or darker_requested)) or (value > 0 and darker_requested) or (value < 0 and brighter_requested):
            unsupported.append("Numerischer Helligkeitswert widerspricht der Richtungsanweisung")
            recognized.append("Widersprüchliche numerische und verbale Helligkeitskorrektur erkannt")
        else:
            normalized = value / 100
            add_video(
                f"Helligkeit {value:+d} Prozent",
                f"eq=brightness={normalized:.2f}",
            )
    elif brighter_requested and darker_requested:
        unsupported.append("Widersprüchliche Anweisungen zur Helligkeit")
        recognized.append("Widersprüchliche Helligkeitskorrekturen erkannt")
    elif brighter_requested:
        add_video("Heller", "eq=brightness=0.08")
    elif darker_requested:
        add_video("Dunkler", "eq=brightness=-0.08")

    # Kontrast
    lower_contrast_requested = _matches(text, (
        r"\bweniger kontrast\b", r"\bkontrast (?:reduzieren|senken|verringern|runtersetzen)\b",
        r"\blower contrast\b", r"\breduce contrast\b",
        r"\bkontrast runterdrehen\b", r"\bkontrast runterregeln\b",
        r"\bkontrast abschwächen\b", r"\bkontrast abschwaechen\b",
        r"\bkontrast verringern\b",
    ))
    higher_contrast_requested = _matches(text, (
        r"\bmehr kontrast\b", r"\bstarker kontrast\b",
        r"\bhigh contrast\b", r"\bkontrast hochdrehen\b",
        r"\bkontrast verstärken\b", r"\bkontrast verstaerken\b",
        r"\bkontrast erhöhen\b", r"\bkontrast erhoehen\b",
    ))
    numeric_contrast_matches = list(re.finditer(
        r"\b(?:kontrast|contrast)\s*(?:auf|um|=)?\s*([+-]?\d{1,6})\s*%",
        text,
    ))
    numeric_contrast_values = {int(match.group(1)) for match in numeric_contrast_matches}
    if len(numeric_contrast_values) > 1:
        unsupported.append("Mehrere unterschiedliche numerische Kontrastwerte sind widersprüchlich")
        recognized.append("Widersprüchliche numerische Kontrastwerte erkannt")
    elif numeric_contrast_values:
        value = next(iter(numeric_contrast_values))
        if not -100 <= value <= 200:
            unsupported.append("Numerischer Kontrast muss zwischen -100 und +200 Prozent liegen")
        elif lower_contrast_requested and higher_contrast_requested:
            unsupported.append("Widersprüchliche Anweisungen zum Kontrast")
            recognized.append("Widersprüchliche Kontrastkorrekturen erkannt")
        elif (value == 0 and (lower_contrast_requested or higher_contrast_requested)) or (value > 0 and lower_contrast_requested) or (value < 0 and higher_contrast_requested):
            unsupported.append("Numerischer Kontrastwert widerspricht der Richtungsanweisung")
            recognized.append("Widersprüchliche numerische und verbale Kontrastkorrektur erkannt")
        else:
            multiplier = 1 + value / 100
            add_video(f"Kontrast {value:+d} Prozent", f"eq=contrast={multiplier:.2f}")
    elif lower_contrast_requested and higher_contrast_requested:
        unsupported.append("Widersprüchliche Anweisungen zum Kontrast")
        recognized.append("Widersprüchliche Kontrastkorrekturen erkannt")
    elif lower_contrast_requested:
        add_video("Weniger Kontrast", "eq=contrast=0.85")
    elif higher_contrast_requested:
        add_video("Mehr Kontrast", "eq=contrast=1.20")

    # Farbsättigung
    more_saturation_requested = _matches(text, (
        r"\bmehr farben\b", r"\bmehr farbe\b",
        r"\bfarben kräftiger machen\b", r"\bfarben kraeftiger machen\b",
        r"\bkräftigere farben\b", r"\bsaettigung erhöhen\b",
        r"\bsättigung erhöhen\b", r"\bfarbsättigung erhöhen\b",
        r"\bfarbsättigung erhoehen\b", r"\berhöhe die farbsättigung\b",
        r"\bmehr sättigung\b", r"\bmehr farbsättigung\b",
        r"\bmehr farbsaettigung\b", r"\bmore saturation\b",
        r"\bvibrant colors\b",
    ))
    less_saturation_requested = _matches(text, (
        r"\bweniger sättigung\b", r"\bfarben reduzieren\b",
        r"\bsättigung (?:senken|reduzieren|verringern)\b",
        r"\bentsättig(?:e|en|t)\b", r"\bdesaturate\b",
        r"\bless saturation\b", r"\bfarbe (?:rausnehmen|entfernen)\b",
        r"\bfarben blasser machen\b", r"\bsaturation down\b",
    ))
    # Keep the complete capture expression grouped: German and English prompt forms.
    numeric_saturation_matches = list(re.finditer(
        r"\b(?:farb)?(?:sättigung|saettigung)\s*(?:auf|um|=)?\s*([+-]?\d{1,6})\s*%|\bsaturation\s*(?:auf|um|=)?\s*([+-]?\d{1,6})\s*%",
        text,
    ))
    numeric_saturation_values = {
        int(match.group(1) or match.group(2)) for match in numeric_saturation_matches
    }
    if len(numeric_saturation_values) > 1:
        unsupported.append("Mehrere unterschiedliche numerische Sättigungswerte sind widersprüchlich")
        recognized.append("Widersprüchliche numerische Sättigungswerte erkannt")
    elif numeric_saturation_values:
        value = next(iter(numeric_saturation_values))
        if not -100 <= value <= 200:
            unsupported.append("Numerische Sättigung muss zwischen -100 und +200 Prozent liegen")
        elif grayscale_requested:
            unsupported.append("Schwarz-Weiß und Farbsättigung widersprechen sich")
            recognized.append("Widersprüchliche Schwarz-Weiß-/Sättigungswünsche erkannt")
        elif (value == 0 and (more_saturation_requested or less_saturation_requested)) or (value > 0 and less_saturation_requested) or (value < 0 and more_saturation_requested):
            unsupported.append("Numerischer Sättigungswert widerspricht der Richtungsanweisung")
            recognized.append("Widersprüchliche numerische und verbale Sättigungsanweisung erkannt")
        else:
            multiplier = 1 + value / 100
            add_video(f"Farbsättigung {value:+d} Prozent", f"eq=saturation={multiplier:.2f}")
    elif grayscale_requested and (more_saturation_requested or less_saturation_requested):
        unsupported.append("Schwarz-Weiß und Farbsättigung widersprechen sich")
        recognized.append("Widersprüchliche Schwarz-Weiß-/Sättigungswünsche erkannt")
    elif more_saturation_requested and less_saturation_requested:
        unsupported.append("Widersprüchliche Anweisungen zur Farbsättigung")
        recognized.append("Widersprüchliche Sättigungskorrekturen erkannt")
    elif more_saturation_requested:
        add_video("Mehr Farbsättigung", "eq=saturation=1.25")
    elif less_saturation_requested:
        add_video("Weniger Farbsättigung", "eq=saturation=0.75")

    # Feste Farbtemperatur-Presets: keine freien FFmpeg-Parameter aus dem Prompt.
    warm_requested = _matches(text, (
        r"\bwärmer\b", r"\bwaermer\b", r"\bwarmer(?: farbton| look)?\b",
        r"\bwarmton\b",
        r"\bwarmes licht\b", r"\bwarm color(?:s)?\b",
        r"\bgoldener(?: farb)?look\b",
    ))
    cool_requested = _matches(text, (
        r"\bkühler\b", r"\bkuehler\b", r"\bkaltton\b",
        r"\bkühles licht\b", r"\bkuehles licht\b",
        r"\bcool color(?:s)?\b", r"\bbläulicher look\b",
    ))
    # Farblooks sind alternative Grundstile und dürfen nicht gestapelt werden.
    sepia_requested = _matches(text, (
        r"\bsepia\b",
        r"\bsepiaton\b",
        r"\bretro[- ]?look\b",
    ))
    requested_color_looks = sum((grayscale_requested, warm_requested, cool_requested, sepia_requested))
    if requested_color_looks > 1:
        unsupported.append("Mehrere unterschiedliche Farblooks im selben Auftrag widersprechen sich")
        recognized.append("Widersprüchliche Farblooks erkannt")
    elif grayscale_requested:
        add_video("Schwarz-Weiß", "hue=s=0")
    elif warm_requested:
        add_video(
            "Warmer Farbton",
            "colorbalance=rs=0.08:gs=0.01:bs=-0.08:rm=0.05:gm=0.00:bm=-0.05",
        )
    elif cool_requested:
        add_video(
            "Kühler Farbton",
            "colorbalance=rs=-0.06:gs=0.00:bs=0.08:rm=-0.04:gm=0.00:bm=0.05",
        )
    elif sepia_requested:
        add_video(
            "Sepia-Retro-Look",
            "colorchannelmixer=.393:.769:.189:0:.349:.686:.168:0:.272:.534:.131",
        )
        if _matches(text, (r"\bretro[- ]?look\b", r"\bsepia retro\b")):
            add_video("Sepia-Retro-Vignette", "vignette")

    # Kontrastreiche Noir-Optik: Schwarz-Weiß mit dezenter Kontraststeigerung.
    noir_requested = _matches(text, (
        r"\bfilm noir\b",
        r"\bnoir[- ]?look\b",
        r"\bnoir stil\b",
    ))
    noir_conflicting_color_looks = warm_requested or cool_requested or sepia_requested
    noir_conflicting_contrast = lower_contrast_requested
    if noir_requested and (noir_conflicting_color_looks or noir_conflicting_contrast):
        unsupported.append("Film-Noir-Look widerspricht einem anderen Farblook oder ausdrücklich reduziertem Kontrast")
        recognized.append("Widersprüchliche Film-Noir-/Farblook-Anforderung erkannt")
        # Konflikt: sämtliche Farblook-Filter entfernen, damit kein widersprüchlicher
        # Effekt unbemerkt ausgeführt wird. Andere unabhängige Editierfilter bleiben.
        conflicting_color_filters = (
            "hue=s=0",
            "colorchannelmixer=.393:.769:.189:0:.349:.686:.168:0:.272:.534:.131",
            "colorbalance=rs=0.08:gs=0.01:bs=-0.08:rm=0.05:gm=0.00:bm=-0.05",
            "colorbalance=rs=-0.06:gs=0.00:bs=0.08:rm=-0.04:gm=0.00:bm=0.05",
        )
        video_filters[:] = [
            item for item in video_filters
            if item not in conflicting_color_filters
        ]
        recognized[:] = [
            item for item in recognized
            if item not in (
                "Schwarz-Weiß", "Sepia-Retro-Look", "Sepia-Retro-Vignette",
                "Warmer Farbton", "Kühler Farbton",
            )
        ]
    elif noir_requested:
        add_video("Film-Noir-Schwarz-Weiß", "hue=s=0")
        add_video("Film-Noir-Kontrast", "eq=contrast=1.20")
        add_video("Film-Noir-Vignette", "vignette")

    # Horizontal spiegeln
    if _matches(text, (
        r"\bhorizontal\b.*\bspiegeln\b",
        r"\bspiegle? (?:das )?(?:video )?horizontal\b",
        r"\bspiegel(?:e|t)? (?:das )?(?:video )?horizontal\b",
        r"\bspiegeln (?:von )?links nach rechts\b",
        r"\bflip (?:the )?(?:video )?horizontally\b",
        r"\bmirror (?:the )?(?:video )?horizontally\b",
    )):
        add_video("Horizontal spiegeln", "hflip")

    # Vertikal spiegeln
    if _matches(text, (
        r"\bvertikal spiegeln\b",
        r"\bspiegle? (?:das )?(?:video )?vertikal\b",
        r"\bspiegel(?:e|t)? (?:das )?(?:video )?vertikal\b",
        r"\bauf den kopf stellen\b",
        r"\bflip (?:the )?(?:video )?vertically\b",
        r"\bmirror (?:the )?(?:video )?vertically\b",
    )):
        add_video("Vertikal spiegeln", "vflip")

    # Audio- und Video-Fades getrennt erkennen und gegensätzliche
    # Ein-/Ausblendungen desselben Mediums nicht stillschweigend kombinieren.
    audio_fade_requested = _matches(text, (
        r"\bton(?:\s+(?:in\s*)?\d{1,2}\s*(?:sekunden?|secs?|s)\s+)?einblenden\b",
        r"\b(?:audio|sound)\s+(?:in\s*)?\d{1,2}\s*(?:sekunden?|secs?|s)\s+fade[- ]?in\b",
        r"\bton einblenden\b",
        r"\baudio fade[- ]?in\b",
        r"\bsound fade[- ]?in\b",
        r"\bton fade[- ]?in\b",
    ))
    explicit_video_fade = _matches(text, (
        r"\bvideo\s+(?:in\s*)?\d{1,2}\s*(?:sekunden?|secs?|s)\s+einblenden\b",
        r"\bvideo fade[- ]?in\b",
        r"\bvideo einblenden\b",
        r"\bsanft einblenden\b",
    ))
    generic_video_fade = (
        _matches(text, (r"\bfade[- ]?in\b",))
        and not audio_fade_requested
    )
    video_fade_in_requested = explicit_video_fade or generic_video_fade

    audio_fade_out_requested = _matches(text, (
        r"\bton(?:\s+in)?\s+\d{1,2}\s*(?:sekunden?|secs?|s)\s+ausblenden\b",
        r"\bton ausblenden\b",
        r"\baudio fade[- ]?out\b",
        r"\bsound fade[- ]?out\b",
        r"\bton fade[- ]?out\b",
    ))
    explicit_video_fade_out = _matches(text, (
        r"\bvideo fade[- ]?out\b",
        r"\bvideo(?:\s+in)?\s+\d{1,2}\s*(?:sekunden?|secs?|s)\s+ausblenden\b",
        r"\bvideo ausblenden\b",
        r"\bsanft ausblenden\b",
    ))
    generic_video_fade_out = (
        _matches(text, (r"\bfade[- ]?out\b",))
        and not audio_fade_out_requested
    )
    video_fade_out_requested = explicit_video_fade_out or generic_video_fade_out

    # Fade-out-Längen werden als begrenzte Marker kodiert; keine Promptwerte
    # gelangen direkt in einen FFmpeg-Filtergraphen. Ohne Angabe bleibt 1s.
    fade_duration_matches = list(re.finditer(
        r"\b(\d{1,2})\s*(?:sekunden?|secs?|s)\s*(?:lang\s*)?"
        r"(?:fade[- ]?(?:in|out)|einblend(?:en|ung)|ausblend(?:en|ung))\b"
        r"|\b(?:fade[- ]?(?:in|out)|einblend(?:en|ung)|ausblend(?:en|ung))\s*(?:in\s*)?"
        r"(\d{1,2})\s*(?:sekunden?|secs?|s)\b"
        r"|\b(?:video|ton|audio|sound)\s+(?:in\s*)?"
        r"(\d{1,2})\s*(?:sekunden?|secs?|s)\s+(?:einblend(?:en|ung)|ausblend(?:en|ung))\b",
        text,
    ))
    requested_fade_seconds = {
        int(next(group for group in match.groups() if group is not None))
        for match in fade_duration_matches
    }
    fade_duration = next(iter(requested_fade_seconds), 1)

    # Channel-scoped wording must not accidentally apply a video-only
    # duration to audio (or vice versa). Generic "fade out in 2 seconds"
    # still intentionally applies to whichever channels are requested.
    # Parse channel-scoped fade-in and fade-out durations in either order.
    # Examples: "Video 3 Sekunden ausblenden" and "video fade-out in 3 seconds".
    scoped_video_fade = re.search(
        r"\bvideo\s+(?:fade[- ]?out\s+(?:in\s*)?(\d{1,2})\s*(?:sekunden?|seconds?|secs?|s)\b|(?:in\s*)?(\d{1,2})\s*(?:sekunden?|seconds?|secs?|s)\s+ausblend(?:en|ung)\b)",
        text,
    )
    scoped_audio_fade = re.search(
        r"\b(?:ton|audio|sound)\s+(?:fade[- ]?out\s+(?:in\s*)?(\d{1,2})\s*(?:sekunden?|seconds?|secs?|s)\b|(?:in\s*)?(\d{1,2})\s*(?:sekunden?|seconds?|secs?|s)\s+ausblend(?:en|ung)\b)",
        text,
    )
    scoped_video_fade_in = re.search(
        r"\bvideo\s+(?:fade[- ]?in\s+(?:in\s*)?(\d{1,2})\s*(?:sekunden?|seconds?|secs?|s)\b|(?:in\s*)?(\d{1,2})\s*(?:sekunden?|seconds?|secs?|s)\s+einblend(?:en|ung)\b)",
        text,
    )
    scoped_audio_fade_in = re.search(
        r"\b(?:ton|audio|sound)\s+(?:fade[- ]?in\s+(?:in\s*)?(\d{1,2})\s*(?:sekunden?|seconds?|secs?|s)\b|(?:in\s*)?(\d{1,2})\s*(?:sekunden?|seconds?|secs?|s)\s+einblend(?:en|ung)\b)",
        text,
    )
    def _fade_seconds(match):
        return int(next(group for group in match.groups() if group is not None))

    scoped_fade_present = bool(
        scoped_video_fade or scoped_audio_fade
        or scoped_video_fade_in or scoped_audio_fade_in
    )
    video_fade_duration = (
        _fade_seconds(scoped_video_fade) if scoped_video_fade
        else (1 if scoped_fade_present else fade_duration)
    )
    audio_fade_duration = (
        _fade_seconds(scoped_audio_fade) if scoped_audio_fade
        else (1 if scoped_fade_present else fade_duration)
    )
    video_fade_in_duration = (
        _fade_seconds(scoped_video_fade_in) if scoped_video_fade_in
        else (1 if scoped_fade_present else fade_duration)
    )
    audio_fade_in_duration = (
        _fade_seconds(scoped_audio_fade_in) if scoped_audio_fade_in
        else (1 if scoped_fade_present else fade_duration)
    )
    scoped_video_duration = scoped_video_fade or scoped_video_fade_in
    scoped_audio_duration = scoped_audio_fade or scoped_audio_fade_in
    independent_channel_fades = bool(
        scoped_video_duration
        and scoped_audio_duration
        and requested_fade_seconds
        == {_fade_seconds(scoped_video_duration), _fade_seconds(scoped_audio_duration)}
    )
    if len(requested_fade_seconds) > 1 and not independent_channel_fades:
        unsupported.append("Mehrere unterschiedliche Fade-Dauern sind widersprüchlich")
    elif any(value < 1 or value > 5 for value in requested_fade_seconds):
        unsupported.append("Fade-Dauer wird nur von 1 bis 5 Sekunden unterstützt")

    if audio_fade_requested and audio_fade_out_requested:
        unsupported.append("Widersprüchliche Ein- und Ausblendung des Tons")
        recognized.append("Widersprüchliche Audio-Fades erkannt")
    else:
        if audio_fade_requested:
            duration = audio_fade_in_duration
            if not 1 <= duration <= 5:
                unsupported.append("Fade-in-Dauer wird nur von 1 bis 5 Sekunden unterstützt")
            else:
                add_audio("Audio-Fade-in", f"AUDIO_FADE_IN_{duration}S")
        if audio_fade_out_requested:
            add_audio("Audio-Fade-out", f"AUDIO_FADE_OUT_{audio_fade_duration}S")

    if video_fade_in_requested and video_fade_out_requested:
        unsupported.append("Widersprüchliche Ein- und Ausblendung des Videos")
        recognized.append("Widersprüchliche Video-Fades erkannt")
    else:
        if video_fade_in_requested:
            duration = video_fade_in_duration
            if not 1 <= duration <= 5:
                unsupported.append("Fade-in-Dauer wird nur von 1 bis 5 Sekunden unterstützt")
            else:
                add_video("Video-Fade-in", f"VIDEO_FADE_IN_{duration}S")
        if video_fade_out_requested:
            add_video("Video-Fade-out", f"VIDEO_FADE_OUT_{video_fade_duration}S")

    # Spiegelachsen werden unabhängig erkannt. Beide zusammen ergeben
    # eine 180-Grad-Spiegelung; eine einzelne Achse bleibt einzeln.
    horizontal_mirror_requested = _matches(text, (
        r"\bhorizontal(?:\s+(?:und|and)\s+vertikal)? spiegeln\b",
        r"\bspiegel(?:e|t)? (?:das )?(?:video )?horizontal und vertikal\b",
        r"\bspiegle? (?:das )?(?:video )?horizontal\b",
        r"\bspiegel(?:e|t)? (?:das )?(?:video )?horizontal\b",
        r"\bspiegeln (?:von )?links nach rechts\b",
        r"\bflip (?:the )?(?:video )?horizontally\b",
        r"\bmirror (?:the )?(?:video )?horizontally\b",
    ))
    vertical_mirror_requested = _matches(text, (
        r"\bvertikal spiegeln\b",
        r"\bspiegle? (?:das )?(?:video )?vertikal\b",
        r"\bspiegel(?:e|t)? (?:das )?(?:video )?vertikal\b",
        r"\bauf den kopf stellen\b",
        r"\bflip (?:the )?(?:video )?vertically\b",
        r"\bmirror (?:the )?(?:video )?vertically\b",
    ))
    generic_mirror_requested = _matches(text, (
        r"\bspiegel(?:n|e|st|t)?\b",
        r"\bmirror\b",
        r"\bflip horizontally\b",
    ))
    if horizontal_mirror_requested or (
        generic_mirror_requested and not vertical_mirror_requested
    ):
        add_video("Horizontal spiegeln", "hflip")
    if vertical_mirror_requested:
        add_video("Vertikal spiegeln", "vflip")

    # Numeric sharpness is bounded and translated to a fixed safe filter shape.
    sharpen_requested = _matches(text, (
        r"\bschärfer\b", r"\bschaerfer\b", r"\bschärfen\b",
        r"\bschärfe\b", r"\bsharpen\b",
    ))
    blur_requested = _matches(text, (
        r"\bweichzeichnen\b", r"\bunscharf\b", r"\bblur\b",
        r"\bsoft focus\b",
    ))
    numeric_sharpness = list(re.finditer(
        r"\b(?:schärfe|schaerfe|sharpness)\s*(?:auf|um|=)?\s*(\d{1,6})\s*%",
        text,
    ))
    sharpness_values = {int(match.group(1)) for match in numeric_sharpness}
    if len(sharpness_values) > 1:
        unsupported.append("Mehrere unterschiedliche Schärfewerte sind widersprüchlich")
        recognized.append("Widersprüchliche numerische Schärfewerte erkannt")
    elif sharpness_values:
        value = next(iter(sharpness_values))
        if not 0 <= value <= 100:
            unsupported.append("Numerische Schärfe muss zwischen 0 und 100 Prozent liegen")
        elif blur_requested:
            unsupported.append("Numerische Schärfe und Weichzeichnen widersprechen sich")
            recognized.append("Widersprüchliche Schärfeeffekte erkannt")
        else:
            amount = value * 0.015
            add_video(f"Schärfe {value} Prozent", f"unsharp=5:5:{amount:.3f}:3:3:0")
    elif sharpen_requested and blur_requested:
        unsupported.append("Schärfen und Weichzeichnen widersprechen sich")
        recognized.append("Widersprüchliche Schärfeeffekte erkannt")
    elif sharpen_requested:
        add_video("Schärfen", "unsharp=5:5:0.8:3:3:0")
    elif blur_requested:
        add_video("Weichzeichnen", "gblur=sigma=2")

    # Vignette
    if _matches(text, (
        r"\bvignette\b",
        r"\bdunkle ecken\b",
    )):
        add_video("Vignette", "vignette")

    # Cinematic-Look: eine einfache lokale Farbkorrektur,
    # keine echte KI-Filmgestaltung.
    if _matches(text, (
        r"\bcinematic\b",
        r"\bkinolook\b",
        r"\bfilm look\b",
    )):
        add_video("Cinematic-Farblook", "eq=contrast=1.15:saturation=1.12")
        add_video("Cinematic-Vignette", "vignette")

    # Sportlicher Fahrzeug-Farblook: lokale Farbkorrektur, keine
    # KI-Änderung von Karosserie, Felgen oder Fahrzeugteilen.
    if _matches(text, (
        r"\baggressiver(?: auto| fahrzeug| wagen| car)? look\b",
        r"\bsportwagen[- ]?edit\b",
        r"\bsupercar[- ]?edit\b",
        r"\bluxury car look\b",
        r"\bluxury car[- ]?edit\b",
        r"\bbmw[- ]?edit\b",
        r"\bbmw\b.*\b(?:edit|look|cinematic)\b",
        r"\bcar cinematic look\b",
    )):
        add_video(
            "Sportlicher Fahrzeug-Farblook",
            "colorbalance=rs=0.08:gs=0.02:bs=-0.08:rm=0.06:gm=0.01:bm=-0.06",
        )
        add_video(
            "Sportlicher Fahrzeug-Kontrast",
            "eq=contrast=1.18:saturation=1.16",
        )

    # Zeitbereich: "von 5 bis 20 Sekunden" oder "erste 10 Sekunden".
    range_pattern = (
        r"\b(?:von|from)\s*(\d+(?:[.,]\d+)?)\s*"
        r"(?:sekunden?|seconds?|s)?\s*(?:bis|to)\s*"
        r"(\d+(?:[.,]\d+)?)\s*(?:sekunden?|seconds?|s)\b"
    )
    first_pattern = (
        r"\b(?:erste[nr]?|first)\s*(\d+(?:[.,]\d+)?)\s*"
        r"(?:sekunden?|seconds?|s)\b"
    )
    last_pattern = (
        r"\b(?:letzten?|last)\s*(\d+(?:[.,]\d+)?)\s*"
        r"(?:sekunden?|seconds?|s)\b"
    )
    range_matches = list(re.finditer(range_pattern, text))
    first_matches = list(re.finditer(first_pattern, text))
    last_matches = list(re.finditer(last_pattern, text))
    trim_requests = {
        ("range", round(float(match.group(1).replace(",", ".")), 3),
         round(float(match.group(2).replace(",", ".")), 3))
        for match in range_matches
    }
    trim_requests.update(
        ("range", 0.0, round(float(match.group(1).replace(",", ".")), 3))
        for match in first_matches
    )
    trim_requests.update(
        ("last", round(float(match.group(1).replace(",", ".")), 3))
        for match in last_matches
    )
    trim_conflict = len(trim_requests) > 1
    if trim_conflict:
        unsupported.append(
            "Mehrere unterschiedliche Schnittbereiche im selben Auftrag sind widersprüchlich"
        )
        recognized.append("Widersprüchliche Schnittwünsche erkannt; kein Schnitt wird angewendet")
    range_match = range_matches[0] if range_matches else None
    first_match = first_matches[0] if first_matches else None
    last_match = last_matches[0] if last_matches else None
    # Bei widersprüchlichen Schnittwünschen keinen Bereich auswählen:
    # sonst könnte der Worker trotz Warnstatus einen willkürlichen Ausschnitt rendern.
    if not trim_conflict:
        if range_match:
            trim_start = float(range_match.group(1).replace(",", "."))
            trim_end = float(range_match.group(2).replace(",", "."))
            if 0 <= trim_start < trim_end <= 600:
                result["trim_start_seconds"] = trim_start
                result["trim_end_seconds"] = trim_end
                recognized.append(
                    f"Zeitraum {trim_start:g} bis {trim_end:g} Sekunden"
                )
            else:
                unsupported.append(
                    "Der Schnittbereich muss zwischen 0 und 600 Sekunden liegen und ein positives Ende haben"
                )
        elif first_match:
            trim_end = float(first_match.group(1).replace(",", "."))
            if 0 < trim_end <= 600:
                result["trim_end_seconds"] = trim_end
                recognized.append(f"Erste {trim_end:g} Sekunden behalten")
            else:
                unsupported.append(
                    "Die Schnittdauer muss zwischen 0 und 600 Sekunden liegen"
                )
        elif last_match:
            trim_last = float(last_match.group(1).replace(",", "."))
            if 0 < trim_last <= 600:
                result["trim_last_seconds"] = trim_last
                recognized.append(f"Letzte {trim_last:g} Sekunden behalten")
            else:
                unsupported.append(
                    "Die Schnittdauer muss zwischen 0 und 600 Sekunden liegen"
                )

    # Geschwindigkeit
    speed = 1.0
    speed_pattern = (
        r"(?:\bx\s*|\bgeschwindigkeit\s*(?:auf\s*)?|\btempo\s*(?:auf\s*)?|\bzeitlupe\s*)"
        r"(\d+(?:[.,]\d+)?)|(\d+(?:[.,]\d+)?)\s*-?\s*(?:x\b|fach\b)"
    )
    dimension_spans = [
        match.span()
        for match in re.finditer(r"\b\d{3,5}\s*[x×]\s*\d{3,5}\b", text)
    ]
    zoom_multiplier_spans = [
        match.span() for match in re.finditer(
            r"\b(?:zoom|zoomen|zooming)\s*\d+(?:[.,]\d+)?\s*(?:-\s*fach|x|×|fach)(?!\w)"
            r"|\b\d+(?:[.,]\d+)?\s*(?:-\s*fach|x|×|fach)\s*(?:zoom|zoomen|zooming)\b",
            text,
        )
    ]
    # Multipliers attached to non-speed qualities (e.g. "2x louder") must
    # not accidentally become playback speed.
    non_speed_multiplier_spans = [
        match.span() for match in re.finditer(
            r"\b\d+(?:[.,]\d+)?\s*(?:-\s*fach|x|×|fach)\s*"
            r"(?:lauter|leiser|louder|quieter|größer|groesser|larger|smaller|höher|hoeher|"
            r"stärker|staerker|weaker|higher|lower)\b",
            text,
        )
    ]
    if non_speed_multiplier_spans:
        unsupported.append(
            "Multiplikatoren für Lautstärke, Größe oder Stärke werden nicht als Wiedergabegeschwindigkeit interpretiert; bitte den gewünschten Effekt ausdrücklich angeben"
        )
    speed_matches = [
        match for match in re.finditer(speed_pattern, text)
        if not any(
            match.start() < end and match.end() > start
            for start, end in (
                dimension_spans + zoom_multiplier_spans + non_speed_multiplier_spans
            )
        )
    ]
    speed_match = speed_matches[0] if speed_matches else None
    requested_speeds = {
        round(float((match.group(1) or match.group(2)).replace(",", ".")), 3)
        for match in speed_matches
    }
    # "2x langsamer/slower" is not a playback multiplier of 2x; applying
    # it literally would speed the clip up in the opposite direction. Reject
    # this ambiguous formulation rather than silently producing the inverse.
    ambiguous_numeric_slower = _matches(text, (
        r"\b\d+(?:[.,]\d+)?\s*(?:-\s*fach|x|×|fach)(?!\w)\s*(?:langsamer|slower)\b",
        r"\b(?:langsamer|slower)\s*(?:(?:um|by|to)\s*)?\d+(?:[.,]\d+)?\s*(?:-\s*fach|x|×|fach)(?!\w)",
    ))
    if ambiguous_numeric_slower:
        unsupported.append(
            "Numerischer Multiplikator mit 'langsamer/slower' ist mehrdeutig; bitte die gewünschte Wiedergabegeschwindigkeit direkt als Faktor angeben (z. B. 0,5x)"
        )
    normal_speed_requested = _matches(text, (
        r"\bnormale geschwindigkeit\b",
        r"\boriginalgeschwindigkeit\b",
        r"\bnormal speed\b",
        r"\boriginal speed\b",
    ))
    faster_requested = _matches(text, (
        r"\bschneller\b", r"\bbeschleunigen\b",
        r"\bspeed up\b", r"\bfaster\b",
    ))
    slower_requested = _matches(text, (
        r"\blangsamer\b", r"\bverlangsamen\b",
        r"\bslow motion\b", r"\bzeitlupe\b",
        r"\bslow down\b", r"\bslower\b",
    ))
    if normal_speed_requested:
        requested_speeds.add(1.0)
    # Only treat a numeric speed and a natural-language speed direction as
    # conflicting when an explicit conjunction connects those speed clauses.
    # A global "und/and" elsewhere (e.g. "2x schneller und heller") must not
    # create a phantom second speed request.
    conjunction = re.compile(r"\b(?:und|and)\b")
    faster_spans = [m.span() for m in re.finditer(
        r"\b(?:schneller|beschleunigen|speed up|faster)\b", text
    )]
    slower_spans = [m.span() for m in re.finditer(
        r"\b(?:langsamer|verlangsamen|slow motion|zeitlupe|slow down|slower)\b", text
    )]
    def direction_is_conjoined(spans: list[tuple[int, int]]) -> bool:
        return any(
            conjunction.search(text[min(speed_match.end(), span[0]):max(speed_match.start(), span[1])])
            for speed_match in speed_matches
            for span in spans
        )
    if faster_requested and (not speed_matches or direction_is_conjoined(faster_spans)):
        requested_speeds.add(1.25)
    if slower_requested and (not speed_matches or direction_is_conjoined(slower_spans)):
        requested_speeds.add(0.8)
    if len(requested_speeds) > 1:
        unsupported.append(
            "Mehrere unterschiedliche Geschwindigkeiten im selben Auftrag sind widersprüchlich"
        )
        recognized.append("Widersprüchliche Geschwindigkeiten erkannt")

    if len(requested_speeds) > 1:
        # Conflicting values are reported above; do not silently apply the first.
        pass
    elif speed_match and not ambiguous_numeric_slower:
        raw_speed = (speed_match.group(1) or speed_match.group(2)).replace(",", ".")
        speed = float(raw_speed)
        if not 0.1 <= speed <= 4.0:
            speed = 1.0  # Invalid input must never leak into the render configuration.
            unsupported.append("Geschwindigkeit muss zwischen 0,1 und 4,0 liegen")
        else:
            speed = round(speed, 2)
            recognized.append(f"{speed:g}".replace(".", ",") + "-fache Geschwindigkeit")

    elif normal_speed_requested:
        speed = 1.0
        recognized.append("Normale Geschwindigkeit")

    elif faster_requested:
        speed = 1.25
        recognized.append("1,25-fache Geschwindigkeit")

    elif slower_requested and not ambiguous_numeric_slower:
        speed = 0.8
        recognized.append("0,8-fache Geschwindigkeit")

    # Feste, moderate Bass-Presets: keine freien Filterparameter aus Prompts.
    bass_boost_negated = _matches(text, (
        r"\b(?:bass|bässe|baesse)\s+(?:nicht|kein(?:en|e)?)\s+(?:verstärken|verstaerken|anheben|boosten)\b",
        r"\b(?:don't|do not|never)\s+(?:boost|increase|raise)\s+(?:the\s+)?bass\b",
        r"\bno\s+bass\s+boost\b",
        r"\bkein(?:en)?\s+bass[- ]boost\b",
        r"\bno\s+bass\s+increase\b",
        r"\b(?:kein(?:en|e)?|ohne)\s+bass(?:-|\s+)?(?:boost|anhebung|verstärkung|verstaerkung)\b",
        r"\b(?:bass|bässe|baesse)\s+(?:bitte\s+)?(?:unverändert|unveraendert|so\s+lassen)\b",
        r"\b(?:don't|do not|never)\s+(?:change|alter)\s+(?:the\s+)?bass\b",
    ))
    bass_reduce_negated = _matches(text, (
        r"\b(?:bass|bässe|baesse)\s+(?:nicht|kein(?:en|e)?)\s+(?:reduzieren|absenken|senken)\b",
        r"\b(?:don't|do not|never)\s+(?:reduce|lower|cut)\s+(?:the\s+)?bass\b",
        r"\bno\s+bass\s+reduction\b",
        r"\bkeine?\s+bassabsenkung\b",
        r"\bno\s+bass\s+cut\b",
        r"\b(?:kein(?:en|e)?|ohne)\s+bass(?:-|\s+)?(?:reduction|absenkung|reduzierung)\b",
        r"\b(?:bass|bässe|baesse)\s+(?:bitte\s+)?(?:nicht|kein(?:en|e)?)\s+mehr\s+(?:reduzieren|absenken|senken)\b",
    ))
    bass_boost_requested = _matches(text, (
        r"\b(?:bass|bässe|baesse)\s*(?:verstärken|verstaerken|anheben|boost(?:en)?)\b",
        r"\bmehr bass\b",
        r"\bbass boost\b",
        r"\bboost the bass\b",
        r"\bbass\b.{0,50}\bsondern\s+(?:den\s+)?(?:verstärken|verstaerken|anheben|boosten)\b",
    )) and not bass_boost_negated
    bass_reduce_requested = _matches(text, (
        r"\b(?:bass|bässe|baesse)\s*(?:reduzieren|absenken|senken)\b",
        r"\bweniger bass\b",
        r"\breduce the bass\b",
        r"\bbass reduction\b",
        r"\bbass\b.{0,50}\bsondern\s+(?:den\s+)?(?:reduzieren|absenken|senken)\b",
    )) and not bass_reduce_negated
    if bass_boost_negated:
        recognized.append("Bassverstärkung ausdrücklich ausgeschlossen")
    if bass_reduce_negated:
        recognized.append("Bassabsenkung ausdrücklich ausgeschlossen")
    if bass_boost_requested and bass_reduce_requested:
        unsupported.append("Widersprüchliche Bass-Anweisungen")
        recognized.append("Widersprüchliche Basskorrektur erkannt")
    elif bass_boost_requested:
        add_audio("Bass moderat verstärken", "bass=g=4.5:f=100:width_type=q:width=1")
    elif bass_reduce_requested:
        add_audio("Bass moderat reduzieren", "bass=g=-4:f=100:width_type=q:width=1")

    treble_boost_negated = _matches(text, (
        r"\b(?:höhen|hohen|treble)\s+(?:nicht|kein(?:e|en)?)\s+(?:verstärken|verstaerken|anheben|boosten)\b",
        r"\b(?:don't|do not|never)\s+(?:boost|increase|raise)\s+(?:the\s+)?(?:treble|highs)\b",
        r"\bno\s+(?:treble|highs)\s+boost\b",
        r"\bkeine?\s+h[oö]henanhebung\b",
        r"\bno\s+(?:treble|highs)\s+increase\b",
        r"\b(?:kein(?:e|en)?|ohne)\s+(?:höhen|hohen|treble)(?:-|\s+)?(?:boost|anhebung|verstärkung|verstaerkung)\b",
        r"\b(?:höhen|hohen|treble)\s+(?:bitte\s+)?(?:unverändert|unveraendert|so\s+lassen)\b",
        r"\b(?:don't|do not|never)\s+(?:change|alter)\s+(?:the\s+)?(?:treble|highs)\b",
    ))
    treble_reduce_negated = _matches(text, (
        r"\b(?:höhen|hohen|treble)\s+(?:nicht|kein(?:e|en)?)\s+(?:reduzieren|absenken|senken)\b",
        r"\b(?:don't|do not|never)\s+(?:reduce|lower|cut)\s+(?:the\s+)?(?:treble|highs)\b",
        r"\bno\s+(?:treble|highs)\s+reduction\b",
        r"\bkeine?\s+h[oö]henabsenkung\b",
        r"\bno\s+(?:treble|highs)\s+cut\b",
        r"\b(?:kein(?:e|en)?|ohne)\s+(?:höhen|hohen|treble)(?:-|\s+)?(?:reduction|absenkung|reduzierung)\b",
        r"\b(?:höhen|hohen|treble)\s+(?:bitte\s+)?(?:nicht|kein(?:e|en)?)\s+mehr\s+(?:reduzieren|absenken|senken)\b"
    ))
    treble_boost_requested = _matches(text, (
        r"\b(?:höhen|hohen|treble)\s*(?:verstärken|verstaerken|anheben|boost(?:en)?)\b",
        r"\bmehr höhen\b", r"\btreble boost\b", r"\bboost the treble\b",
        r"\b(?:höhen|hohen|treble)\b.{0,50}\bsondern\s+(?:die\s+)?(?:verstärken|verstaerken|anheben|boosten)\b",
    )) and not treble_boost_negated
    treble_reduce_requested = _matches(text, (
        r"\b(?:höhen|hohen|treble)\s*(?:reduzieren|absenken|senken)\b",
        r"\bweniger höhen\b", r"\breduce the treble\b",
        r"\b(?:höhen|hohen|treble)\b.{0,50}\bsondern\s+(?:die\s+)?(?:reduzieren|absenken|senken)\b",
    )) and not treble_reduce_negated
    if treble_boost_negated:
        recognized.append("Höhenanhebung ausdrücklich ausgeschlossen")
    if treble_reduce_negated:
        recognized.append("Höhenabsenkung ausdrücklich ausgeschlossen")
    if treble_boost_requested and treble_reduce_requested:
        unsupported.append("Widersprüchliche Höhen-Anweisungen")
        recognized.append("Widersprüchliche Höhenkorrektur erkannt")
    elif treble_boost_requested:
        add_audio("Höhen moderat verstärken", "treble=g=3:f=4000:width_type=q:width=1")
    elif treble_reduce_requested:
        add_audio("Höhen moderat reduzieren", "treble=g=-3:f=4000:width_type=q:width=1")

    # Festes Sprachverständlichkeit-Preset: tieffrequentes Rumpeln sanft filtern
    # und Präsenz anheben; keine behauptete KI-Rauschunterdrückung.
    voice_clarity_negated = _matches(text, (
        r"\b(?:stimme|sprache|dialog)\s+(?:nicht|kein(?:e|en)?)\s+(?:klarer|verständlicher|verstaendlicher)\b",
        r"\b(?:voice|speech|dialogue)\s+(?:not|no)\s+(?:clearer|clear|clarity)\b",
        r"\b(?:don't|do not|never)\s+(?:make\s+)?(?:the\s+)?(?:voice|speech|dialogue)\s+clearer\b",
        r"\b(?:don't|do not|never)\s+(?:improve|enhance)\s+(?:the\s+)?(?:voice|speech|dialogue)\s+clarity\b",
        r"\b(?:kein|ohne)\s+(?:sprachverständlichkeit|sprachverstaendlichkeit|voice clarity)\b",
    ))
    voice_clarity_requested = _matches(text, (
        r"\bstimme\s+(?:klarer|verständlicher|verstaendlicher)\b",
        r"\b(?:dialog|sprache)\s+(?:klarer|verständlicher|verstaendlicher)\b",
        r"\b(?:voice|speech|dialogue)\s+clarity\b",
        r"\bmake (?:the )?(?:voice|speech|dialogue) clearer\b",
        r"\bclearer speech\b",
    )) and not voice_clarity_negated
    if voice_clarity_requested:
        add_audio("Sprachverständlichkeit (festes Preset)", "highpass=f=90")
        add_audio("Sprachverständlichkeit (festes Preset)", "treble=g=2.5:f=3500:width_type=q:width=1")

    # Eine ausdrücklich angeforderte Höhenkorrektur hat Vorrang vor dem
    # Präsenz-Boost des Sprach-Presets. So werden widersprüchliche oder
    # unnötig doppelte Höhenanhebungen nicht hintereinander geschaltet.
    if voice_clarity_requested and (treble_boost_requested or treble_reduce_requested):
        clarity_treble_filter = "treble=g=2.5:f=3500:width_type=q:width=1"
        if clarity_treble_filter in audio_filters:
            audio_filters.remove(clarity_treble_filter)
            recognized.append(
                "Explizite Höhenkorrektur ersetzt Höhenanhebung des Sprach-Presets"
            )

    # Festes Telefonband-Preset: begrenzt Sprache auf einen schmalen Frequenzbereich.
    # Das ist ein klassischer EQ-Effekt, keine Sprachsynthese oder KI-Stimmenbearbeitung.
    telephone_effect_negated = _matches(text, (
        r"\b(?:kein(?:en|e)?|nicht|ohne)\s+(?:telefon|telephone|phone)(?:-?(?:filter|effekt|sound))?\b",
        r"\b(?:no|not|without|don't|do not)\s+(?:add\s+)?(?:a\s+)?(?:telephone|phone)\s+(?:filter|effect)\b",
    ))
    telephone_effect_requested = _matches(text, (
        r"\b(?:telefon|telephone|phone)(?:[- ]?(?:filter|effekt|effect|sound))\b",
        r"\b(?:wie|klingt wie|sound like)\s+(?:(?:am|a)\s+)?(?:telefon|telephone|phone)\b",
        r"\b(?:telephone|phone)\s+(?:voice|call)\s+(?:effect|sound)\b",
        r"\btelefonstimme\b",
    )) and not telephone_effect_negated
    if telephone_effect_requested:
        add_audio("Telefonband-Effekt (festes EQ-Preset)", "highpass=f=300")
        add_audio("Telefonband-Effekt (festes EQ-Preset)", "lowpass=f=3400")

    # Festes FFT-Denoise-Preset für moderates Hintergrundrauschen.
    # Kein KI-Enhancement und kein Ersatz für saubere Aufnahmebedingungen.
    noise_reduction_negated = _matches(text, (
        r"\b(?:hintergrundrauschen|rauschen)\s+(?:nicht|kein(?:e|en)?)\s+(?:reduzieren|entfernen|mindern)\b",
        r"\b(?:don't|do not|never)\s+(?:reduce|remove|suppress)\s+(?:the\s+)?(?:background\s+)?noise\b",
        r"\bno\s+(?:background\s+)?noise\s+reduction\b",
        r"\b(?:keine?|ohne)\s+(?:fft[- ]?)?rausch(?:en)?(?:s|unterdrückung|unterdrueckung|minderung)\b",
        r"\b(?:keine?|ohne|without|no)\s+(?:noise\s+reduction|denoising)\b",
    ))
    noise_reduction_requested = _matches(text, (
        r"\bhintergrundrauschen\s+(?:reduzieren|entfernen|mindern)\b",
        r"\brauschen\s+(?:reduzieren|entfernen|mindern)\b",
        r"\b(?:noise reduction|reduce background noise|remove background noise|audio noise reduction)\b",
        r"\b(?:audio|ton)\s+(?:rauschen|noise)\s+(?:reduzieren|entfernen|mindern|reduce|remove)\b",
        r"\bdenoise audio\b",
    )) and not noise_reduction_negated
    if noise_reduction_negated:
        recognized.append("Rauschminderung ausdrücklich ausgeschlossen")
    elif noise_reduction_requested:
        add_audio("Moderate FFT-Rauschminderung", "afftdn=nf=-25:tn=1")

    # Dezentes, festes Echo-Preset (kein frei parametrisierter Filtergraph).
    echo_negated = _matches(text, (
        r"\b(?:kein(?:en|e)?|nicht|ohne)\s+(?:echo|hall|reverb)(?:\s+(?:hinzufügen|hinzufuegen|erzeugen))?\b",
        r"\b(?:echo|hall|reverb)\s+(?:nicht|kein|ohne|not|no)\s+(?:hinzufügen|hinzufuegen|erzeugen|add|apply|create)?\b",
        r"\b(?:don't|do not|not|without|no)\s+(?:add|apply|create)?\s*(?:an?\s+)?(?:echo|hall|reverb)\b",
        r"\b(?:add|apply|create)\s+(?:no|not|without)\s+(?:an?\s+)?(?:echo|hall|reverb)\b",
        r"\b(?:avoid|skip|omit|prevent)\s+(?:adding\s+)?(?:an?\s+)?(?:echo|hall|reverb)\b",
        r"\b(?:don't|do not|never)\s+(?:add|apply|create|use|enable|include|insert)\s+(?:any\s+)?(?:an?\s+)?(?:echo|hall|reverb)\b",
        r"\b(?:no|not)\s+(?:echo|hall|reverb)\s+(?:please|at all|whatsoever)\b",
        r"\b(?:no|not)\s+(?:echo|hall|reverb)\s+(?:should|must|is to)\s+(?:be\s+)?(?:added|applied|created|used|enabled)\b",
        r"\b(?:don't|do not|never)\s+(?:put|place)\s+(?:any\s+)?(?:an?\s+)?(?:echo|hall|reverb)\s+(?:on|in)\b",
        r"\b(?:keep|leave)\s+(?:the\s+)?(?:audio|sound)\s+(?:dry|without\s+(?:echo|reverb))\b",
        r"\b(?:i\s+)?(?:don't|do not|never)\s+(?:want|need)\s+(?:any\s+)?(?:echo|hall|reverb)(?:\s+(?:added|applied))?\b",
    ))
    echo_requested = _matches(text, (
        r"\b(?:echo|hall|reverb)\s+(?:hinzufügen|hinzufuegen|erzeugen|add|apply)\b",
        r"\b(?:füge|fuege|add|apply|create|erzeuge|erstellen)\b.{0,30}\b(?:echo|hall|reverb)\b",
        r"\b(?:echo effect|echo preset|subtle echo|subtle reverb|light reverb|mild reverb)\b",
        r"\b(?:dezenter|leichter|sanfter)\s+(?:hall|echo)\b",
        r"\b(?:mit|with)\s+(?:einem?\s+)?(?:echo|hall)\b",
    )) and not echo_negated
    if echo_requested:
        add_audio("Dezenter Echoeffekt", "aecho=0.8:0.88:60:0.4")

    # Sichere Lautheitsnormalisierung mit festem EBU-R128-Zielprofil.
    normalization_negated = _matches(text, (
        r"\b(?:ton|audio|lautstärke|lautstaerke)\s+(?:bitte\s+)?(?:nicht|nie)\s+normalisieren\b",
        r"\b(?:don't|do not|never)\s+(?:normalize|normalise)\s+(?:the\s+)?(?:audio|sound|loudness)\b",
        r"\bno\s+(?:audio\s+)?(?:loudness\s+)?normalization\b",
        r"\bwithout\s+(?:audio\s+)?(?:loudness\s+)?normalization\b",
        r"\b(?:keine?|ohne)\s+(?:audio[- ]?)?(?:lautheits[- ]?)?normalisierung\b",
    ))
    normalization_requested = _matches(text, (
        r"\bton normalisieren\b",
        r"\baudio normalisieren\b",
        r"\blautstärke ausgleichen\b",
        r"\blautstaerke ausgleichen\b",
        r"\bnormalize audio\b",
        r"\baudio normalization\b",
        r"\bloudness normalization\b",
    )) and not normalization_negated
    if normalization_negated:
        recognized.append("Lautheitsnormalisierung ausdrücklich ausgeschlossen")
    elif normalization_requested:
        add_audio(
            "Audio-Lautheit normalisieren",
            "loudnorm=I=-16:TP=-1.5:LRA=11",
        )

    # Audio
    remove_audio = _matches(text, (
        r"\bstumm\b",
        r"\bohne ton\b",
        r"\bton entfernen\b",
        r"\bton ausschalten\b",
        r"\bmute\b",
        r"\bno audio\b",
    ))

    volume_matches = list(re.finditer(
        r"(?:\blautstärke\b|\blautstaerke\b|\bton\b|\bvolume\b|\b(?:hintergrund)?musik(?:lautstärke|lautstaerke)?\b|\bmusic(?:\s+volume)?\b|\baudio(?:\s+volume)?\b)"
        r"\s*(?:normalisieren\s+und\s+)?(?:auf|to)?\s*(-?\d+)(?![\d.,])\s*(?:%|prozent|percent)",
        text,
    ))
    malformed_decimal_volume = _matches(text, (
        r"(?:\blautstärke\b|\blautstaerke\b|\bton\b|\bvolume\b|\b(?:hintergrund)?musik(?:lautstärke|lautstaerke)?\b|\bmusic(?:\s+volume)?\b|\baudio(?:\s+volume)?\b)"
        r"\s*(?:normalisieren\s+und\s+)?(?:auf|to)?\s*-?\d+[.,]\d+\s*(?:%|prozent|percent)",
    ))
    if malformed_decimal_volume:
        unsupported.append(
            "Tonlautstärke muss als ganze Prozentzahl zwischen 0 und 200 angegeben werden"
        )

    volume_values = {
        int(match.group(1)) for match in volume_matches
    }
    volume_conflict = len(volume_values) > 1
    relative_volume_up_requested = _matches(text, (
        r"\bton lauter\b", r"\blauter machen\b", r"\blauter\b",
        r"\bvolume up\b", r"\blouder audio\b", r"\blouder\b", r"\b(?:increase|boost|raise)\s+(?:the\s+)?(?:audio|sound|volume)\b", r"\bturn\s+up\s+(?:the\s+)?(?:audio|sound|volume)\b", r"\b(?:lautstärke|lautstaerke|ton|audio|musik)\s+(?:erhöhen|erhoehen|steigern|anheben|verstärken|verstaerken|boosten|hochdrehen|hochregeln)\b",
        r"\b(?:dreh|drehe|dreht)\s+(?:(?:den|die|das|der)\s+)?(?:ton|audio|musik|lautstärke|lautstaerke)\s+(?:hoch|auf)\b",
        r"\b(?:mach|mache|macht)\s+(?:(?:den|die|das|der)\s+)?(?:ton|audio|musik|lautstärke|lautstaerke)\s+(?:lauter|hoch|auf)\b",
        r"\b(?:lautstärke|lautstaerke|ton|audio|musik)\s+(?:aufdrehen|hochdrehen|hochregeln)\b",
    ))
    relative_volume_down_requested = _matches(text, (
        r"\bton leiser\b", r"\bleiser machen\b", r"\bleiser\b",
        r"\bvolume down\b", r"\bquieter audio\b", r"\bquieter\b", r"\b(?:decrease|lower|reduce)\s+(?:the\s+)?(?:audio|sound|volume)\b", r"\bturn\s+down\s+(?:the\s+)?(?:audio|sound|volume)\b", r"\b(?:lautstärke|lautstaerke|ton|audio|musik)\s+(?:senken|absenken|reduzieren|verringern|dämpfen|daempfen|runterdrehen|herunterdrehen|runterregeln)\b",
        r"\b(?:dreh|drehe|dreht)\s+(?:(?:den|die|das|der)\s+)?(?:ton|audio|musik|lautstärke|lautstaerke)\s+(?:runter|herunter)\b",
        r"\b(?:mach|mache|macht)\s+(?:(?:den|die|das|der)\s+)?(?:ton|audio|musik|lautstärke|lautstaerke)\s+(?:leiser|runter|herunter)\b",
        r"\b(?:lautstärke|lautstaerke|ton|audio|musik)\s+(?:runterdrehen|herunterdrehen|runterregeln)\b",
    ))
    # Negated direction words must not be treated as active requests. This
    # handles concise corrections such as "not louder, quieter instead".
    relative_volume_up_negated = _matches(text, (
        r"\b(?:nicht|kein|no|not)\s+(?:ton\s+)?(?:lauter|louder)\b",
        r"\b(?:don't|do not)\s+(?:make\s+(?:it\s+)?)?louder\b",
        r"\b(?:don't|do not|never)\s+(?:make\s+(?:it|the\s+)?(?:audio|sound|volume)\s+)?louder\b",
        r"\b(?:don't|do not|never)\s+(?:make\s+(?:the\s+)?(?:audio|sound|volume)\s+)?(?:audio|sound|volume)\s+(?:go\s+)?up\b",
        r"\b(?:don't|do not|never)\s+(?:increase|boost|raise|turn\s+up)\s+(?:the\s+)?(?:audio|sound|volume)\b",
        r"\b(?:nicht|kein|keine|nie)\s+(?:die\s+)?(?:lautstärke|lautstaerke|ton|audio)\s+(?:erhöhen|erhoehen|steigern|anheben|verstärken|verstaerken|boosten|hochdrehen|hochregeln)\b",
        r"\b(?:lautstärke|lautstaerke|ton|audio)\s+(?:nicht|nie)\s+(?:erhöhen|erhoehen|steigern|anheben|verstärken|verstaerken|boosten|hochdrehen|hochregeln)\b",
        r"\b(?:dreh|drehe|dreht)\s+(?:(?:den|die|das|der)\s+)?(?:ton|audio|musik|lautstärke|lautstaerke)\s+nicht\s+(?:hoch|auf)\b",
        r"\b(?:mach|mache|macht)\s+(?:(?:den|die|das|der)\s+)?(?:ton|audio|musik|lautstärke|lautstaerke)\s+nicht\s+(?:lauter|hoch|auf)\b",
    ))
    relative_volume_down_negated = _matches(text, (
        r"\b(?:nicht|kein|no|not)\s+(?:ton\s+)?(?:leiser|quieter)\b",
        r"\b(?:don't|do not)\s+(?:make\s+(?:it\s+)?)?quieter\b",
        r"\b(?:don't|do not|never)\s+(?:decrease|lower|reduce|turn\s+down)\s+(?:the\s+)?(?:audio|sound|volume)\b",
        r"\b(?:nicht|kein|keine|nie)\s+(?:die\s+)?(?:lautstärke|lautstaerke|ton|audio)\s+(?:senken|absenken|reduzieren|verringern|dämpfen|daempfen|runterdrehen|herunterdrehen|runterregeln)\b",
        r"\b(?:lautstärke|lautstaerke|ton|audio)\s+(?:nicht|nie)\s+(?:senken|absenken|reduzieren|verringern|dämpfen|daempfen|runterdrehen|herunterdrehen|runterregeln)\b",
        r"\b(?:dreh|drehe|dreht)\s+(?:(?:den|die|das|der)\s+)?(?:ton|audio|musik|lautstärke|lautstaerke)\s+nicht\s+(?:runter|herunter)\b",
        r"\b(?:mach|mache|macht)\s+(?:(?:den|die|das|der)\s+)?(?:ton|audio|musik|lautstärke|lautstaerke)\s+nicht\s+(?:leiser|runter|herunter)\b",
    ))
    relative_volume_up = relative_volume_up_requested and not relative_volume_up_negated
    relative_volume_down = relative_volume_down_requested and not relative_volume_down_negated
    relative_volume_conflict = relative_volume_up and relative_volume_down
    volume_match = volume_matches[0] if volume_matches else None

    if remove_audio:
        recognized.append("Ton entfernen")
        # Bei rückwärts abgespieltem, anschließend stummgeschaltetem Video
        # ist areverse redundant und darf den Auftrag nicht blockieren.
        if audio_filters == ["areverse"] and "reverse" in video_filters:
            audio_filters.clear()
            recognized = [
                item for item in recognized
                if item != "Ton rückwärts abspielen"
            ]
        # In a mute request, an otherwise unqualified "auf 80 Prozent setzen"
        # commonly refers to volume. Keep video-property percentages excluded.
        implicit_percent_audio_edit = _matches(text, (
            r"\bauf\s+\d{1,3}\s*(?:%|prozent|percent)\s*(?:setzen|stellen|einstellen)\b",
        )) and not _matches(text, (
            r"\bhelligkeit\b", r"\bbrightness\b", r"\bsättigung\b",
            r"\bsaturation\b", r"\bkontrast\b", r"\bcontrast\b",
            r"\bgeschwindigkeit\b", r"\bspeed\b",
        ))
        mute_conflicts_with_audio_edits = bool(audio_filters or volume_match or implicit_percent_audio_edit or (relative_volume_up or relative_volume_down))
        if mute_conflicts_with_audio_edits:
            unsupported.append(
                "Ton entfernen kann nicht gleichzeitig mit Audioeffekten oder Lautstärkeänderungen ausgeführt werden"
            )
            # Mute wins deterministically; never retain audio filters for a silent render.
            audio_filters.clear()

    elif volume_conflict:
        unsupported.append(
            "Mehrere unterschiedliche Lautstärkewerte im selben Auftrag sind widersprüchlich"
        )

    elif volume_match:
        relative_volume_requested = relative_volume_up or relative_volume_down
        if relative_volume_requested:
            unsupported.append(
                "Expliziter Lautstärkewert und relative Lautstärkeänderung widersprechen sich"
            )
        else:
            percentage = int(volume_match.group(1))
            if not 0 <= percentage <= 200:
                unsupported.append(
                    "Tonlautstärke muss zwischen 0 und 200 Prozent liegen"
                )
            else:
                factor = percentage / 100
                factor_text = f"{factor:.2f}".rstrip("0").rstrip(".")
                add_audio(
                    f"Tonlautstärke {percentage} Prozent",
                    f"volume={factor_text}",
                )

    elif relative_volume_conflict:
        unsupported.append(
            "Relative Lautstärkeänderungen nach oben und unten widersprechen sich"
        )

    elif relative_volume_up:
        add_audio("Ton lauter", "volume=1.5")

    elif relative_volume_down:
        add_audio("Ton leiser", "volume=0.7")

    # Funktionen, die echte KI oder weitere Module benötigen.
    unsupported_rules = (
        (r"\b(?:echo|hall|reverb)\b.*\b(?:entfernen|reduzieren|remove|reduce|cancel)\b|\b(?:entfernen|entfern|reduzieren|reduce|remove|cancel)\b.*\b(?:echo|hall|reverb)\b|\b(?:echo|hall) cancellation\b", "Echo- oder Hallentfernung"),
        (r"\bwidebody\b|\bfahrzeug.?styling\b", "Fahrzeugkarosserie per KI verändern"),
        (r"\b(?:hintergrund|background)\b.*\b(?:entfernen|löschen|loeschen|ersetzen|austauschen|remove|replace|swap)\b|\b(?:entferne|entfern|lösche|loesche|ersetze|tausche)\b.*\b(?:hintergrund|background)\b", "Hintergrund entfernen oder ersetzen"),
        (r"\blippen.?sync\b|\blip sync\b|\blippensynchron\b", "Lippensynchronisation"),
        (r"\bstimme klonen\b|\bvoice cloning\b", "Stimmenklonen"),
        (r"\bneues video generieren\b|\bvideo generieren\b|\btext to video\b", "KI-Videogenerierung"),
        (r"\bbild zu video\b|\bimage to video\b", "Bild-zu-Video-Generierung"),
        (r"\bauto umlackieren\b|\bwagen umlackieren\b|\bfahrzeugfarbe ändern\b", "Fahrzeugfarbe per KI ändern"),
        (r"\bauto umbauen\b|\bfelgen ändern\b|\bbodykit\b|\bspoiler hinzufügen\b", "Fahrzeugumbau per KI"),
        (r"\bobjekt entfernen\b|\bperson entfernen\b|\bgegenstand entfernen\b", "Objektentfernung"),
        (r"\bgesicht ändern\b|\bface swap\b|\bgesicht ersetzen\b", "Gesichtsveränderung"),
        (r"\bneue szene\b|\bweitere szene\b|\bscene generation\b", "Neue KI-Szenen erzeugen"),
        (r"\b(?:musik|music|hintergrundmusik|soundtrack)\b.*\b(?:hinzufügen|hinzufuegen|hinzu|add|einfügen|einfuegen)\b|\b(?:füge|fuege|erstelle|erzeuge|generiere|generate|create|add)\b.*\b(?:musik|music|hintergrundmusik|soundtrack)\b|\b(?:hintergrundmusik|soundtrack) (?:erstellen|generieren)\b|\bmusic generation\b", "Musik generieren oder hinzufügen"),
        (r"\b(?:sound effects?|soundeffekte?|[\w-]*geräusche?)\b.*\b(?:hinzufügen|hinzufuegen|hinzu|add|erstellen|generieren|erzeugen)\b|\b(?:füge|fuege|erstelle|erzeuge|generiere|generate|add)\b.*\b(?:sound effects?|soundeffekte?|[\w-]*geräusche?)\b", "Soundeffekte generieren oder hinzufügen"),
        (r"\b(?:voice.?over|sprechertext|off.?stimme|voiceover)\b|\bstimme einsprechen lassen\b|\bnarration (?:erstellen|generieren)\b", "KI-Sprachaufnahme und Voice-over"),
        (r"\b(?:untertitel|subtitles?|captions?)\b.*\b(?:hinzufügen|hinzufuegen|hinzu|erstellen|generieren|create|add)\b|\b(?:füge|fuege|erstelle|erzeuge|generiere|generate|add|create)\b.*\b(?:untertitel|subtitles?|captions?)\b|\bautomatische untertitel\b", "Automatische Untertitel"),
        (r"\b(?:untertitel|subtitles?) (?:übersetzen|uebersetzen|translate)\b|\b(?:übersetze|uebersetze|translate) (?:bitte )?(?:die )?(?:untertitel|subtitles?)\b|\bvideo (?:übersetzen|uebersetzen)\b", "Untertitel- und Videoübersetzung"),
        (r"\b(?:video|clip)\b.*\b(?:verlängern|verlaengern|extend)\b|\b(?:verlängere|verlaengere|erweitere|extend)\b.*\b(?:video|clip)\b", "Video per KI verlängern"),
        (r"\b(?:längere|laengere) version (?:erstellen|generieren)\b|\bmehrere varianten (?:erstellen|generieren)\b", "Automatische Video-Varianten"),
        (r"\b(?:tiktok|reels?)\b.*\b(?:analyse|analysieren|trends?)\b|\bcontent analyse\b|\banalysiere? (?:bitte )?(?:die )?(?:tiktok|reels?)\b|\b(?:analysiere?|analysieren|analyse|analyze)\b.*\b(?:tiktok|reels?|content|trends?)\b", "TikTok- und Content-Analyse"),
        (r"\b(?:cross[- ]?fades?|xfade|acrossfade)\b|\büberblendungen? (?:zwischen|von) szenen\b|\bueberblendungen? (?:zwischen|von) szenen\b|\bscene transitions?\b|\bszenenübergänge?\b|\bszenenuebergaenge?\b", "Automatische Szenenübergänge"),
        (r"\b(?:video|bild)\b.*\b(?:stabilisieren|stabilisierung|verwacklung entfernen|stabilize|stabilization)\b|\b(?:stabilisiere|stabilisieren|stabilize)\b.*\b(?:video|aufnahme|clip)\b", "KI-Videostabilisierung"),
        (r"\b(?:hochskalieren|upscalen|upscale|super resolution)\b|\b(?:4k|8k)\b.*\b(?:verbessern|hochskalieren|upscale)\b|\b(?:skaliere|skaliert|scale|upscale)\b.*\b(?:video|clip)\b.*\b(?:4k|8k)\b", "KI-Auflösungsverbesserung"),
        (r"\b(?:objekt|person|auto|fahrzeug)\b.*\b(?:verfolgen|tracken|tracking)\b|\b(?:verfolge|verfolgen|tracke|track)\b.*\b(?:objekt|person|auto|fahrzeug)\b|\bobject tracking\b", "Objekt- und Personen-Tracking"),
        (r"\b(?:zeitlupe|slow motion)\b.*\b(?:flüssiger|fluessiger|interpolieren|smooth)\b|\b(?:flüssige|fluessige|smooth)\b.*\b(?:zeitlupe|slow motion)\b|\b(?:frame interpolation|zwischenbilder berechnen)\b", "KI-Zwischenbildberechnung für Zeitlupe"),
        (r"\b(?:greenscreen|green screen|chroma key|chromakey)\b|\b(?:grünen|gruenen) hintergrund\b.*\b(?:transparent|entfernen|ersetzen)\b", "Greenscreen- und Chroma-Key-Compositing"),
        (r"\b(?:wasserzeichen|watermark)\b.*\b(?:entfernen|löschen|loeschen|remove)\b|\b(?:entferne|entfern|lösche|loesche|remove)\b.*\b(?:wasserzeichen|watermark)\b", "Wasserzeichen entfernen"),
        (r"\b(?:kennzeichen|nummernschild|license plate)\b.*\b(?:verpixeln|unkenntlich|blur|blurren|verdecken)\b|\b(?:verpixele|verpixel|verberge|blur)\b.*\b(?:kennzeichen|nummernschild|license plate)\b", "Kennzeichen unkenntlich machen"),
    )

    for pattern, feature in unsupported_rules:
        if _matches(text, (pattern,)):
            if feature not in unsupported:
                unsupported.append(feature)

    # Eine 180-Grad-Drehung besteht aus beiden Spiegelachsen. Werden
    # dieselben Achsen zusätzlich angefordert, heben sie sich paarweise auf.
    # Die verbleibenden Filter entsprechen exakt der kombinierten Geometrie.
    if rotate_180 and requested_rotations == 1:
        if horizontal_mirror_requested and vertical_mirror_requested:
            video_filters[:] = [
                item for item in video_filters if item not in ("hflip", "vflip")
            ]
            recognized.append("180-Grad-Drehung und beide Spiegelachsen zu keiner Drehung normalisiert")
        elif horizontal_mirror_requested:
            video_filters[:] = [item for item in video_filters if item != "hflip"]
            recognized.append("180-Grad-Drehung plus horizontale Spiegelung zu vertikaler Spiegelung normalisiert")
        elif vertical_mirror_requested:
            video_filters[:] = [item for item in video_filters if item != "vflip"]
            recognized.append("180-Grad-Drehung plus vertikale Spiegelung zu horizontaler Spiegelung normalisiert")

    # Lautheitsnormalisierung muss nach einer expliziten Pegeländerung laufen.
    # Sonst würde ein nachgeschalteter volume-Filter das EBU-R128-Ziel
    # und die True-Peak-Begrenzung wieder verändern.
    loudnorm_filter = "loudnorm=I=-16:TP=-1.5:LRA=11"
    if loudnorm_filter in audio_filters:
        audio_filters.remove(loudnorm_filter)
        audio_filters.append(loudnorm_filter)

    result["video_filters"] = video_filters
    result["audio_filters"] = audio_filters
    result["speed"] = speed
    result["remove_audio"] = remove_audio
    result["recognized"] = recognized
    result["unsupported"] = unsupported

    if recognized and unsupported:
        result["status"] = "partial"
    elif recognized:
        result["status"] = "ready"
    elif unsupported:
        result["status"] = "unsupported"
    else:
        result["status"] = "unrecognized"

    return result
