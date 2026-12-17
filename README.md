# AI VIDEO MONSTER

Telegram-Bot für lokale Videobearbeitung mit FFmpeg und optionaler externer Text-zu-Video-Generierung.

## Aktueller Funktionsumfang

- Telegram-Upload von Videos und Bearbeitungsauftrag als Text
- Lokale Verarbeitung mit FFmpeg
- Job-Warteschlange mit Worker und separater Zustellung
- Statusabfrage über `/status`, Systemcheck über `/health`
- Begrenzte Wiederholungen, Abbruch- und Aufräumlogik
- Automatisierte Tests über GitHub Actions
- Lokale Szenenwechsel-Analyse mit FFmpeg (ohne externe KI-API)
- SRT-/WebVTT-Untertitel mit sicherer ASS-Erzeugung, TikTok-Stilen, Positionen und Animationen
- Optionale lokale Whisper-Worterkennung, Audio-Zeitmarken und manuelle Untertitelkorrektur
- Visuelle Untertitelvorschau mit echtem FFmpeg-Render

Die tatsächlich unterstützten lokalen Prompt-Befehle stehen in [PROMPTS.md](PROMPTS.md). Noch nicht implementierte KI-Funktionen werden nicht als erfolgreich ausgegeben.

## Lokale Szenen-Analyse

Die Szenen-Analyse erkennt harte Bildwechsel lokal anhand des FFmpeg-Scene-Scores. Sie benötigt keine Agnes- oder andere KI-API und liefert Zeitstempel für erkannte Schnitte. Unterstützt werden reguläre Videodateien mit genau einer aktiven Videospur und einer Dauer von höchstens zehn Minuten; eingebettetes Cover-Art wird ignoriert. Der Schwellenwert liegt zwischen `0.05` und `0.95`, standardmäßig bei `0.30`.

Aufruf im Telegram-Bot: Sende ein Video und starte `/analyze` oder konfiguriere den Schnitt mit `/analyze 0.30 20 8 auto` (Schwellenwert, Zieldauer in Sekunden, maximale Szenenzahl, Auflösung `auto`, `720p` oder `1080p`). Die Dauer ist auf 5–60 Sekunden und die Szenenzahl auf 1–10 begrenzt. `auto` wählt 1080p ab 512 MiB freiem Speicher, andernfalls 720p. Der Bot segmentiert die Aufnahme anhand erkannter Schnittpunkte, listet alle Szenen-Intervalle mit Start und Ende auf, erzeugt Szenen-Vorschaubilder und erstellt einen chronologischen TikTok-Schnittplan (9:16, 1080x1920, 30 FPS). Anschließend rendert FFmpeg daraus automatisch eine echte MP4-Datei mit den ausgewählten Segmenten, übernimmt eine vorhandene Audiospur und sendet das fertige Video im Telegram-Chat. Der Export ist auf 45 MiB begrenzt; vor der Veröffentlichung werden Auflösung, Bildrate, Laufzeit, Streams und Dateigröße geprüft. Das Original bleibt für deinen normalen Bearbeitungs-Prompt vorgemerkt.

Aufruf aus Python:

```python
from engines.scene_analysis import analyze_scenes

report = await analyze_scenes("videos/input.mp4")
print(report["scene_changes_seconds"])
```

Das Ergebnis enthält Videodauer, Schnittzeitpunkte, Bild-/Bewegungs-Messwerte und optional erkannte Objekte. Der TikTok-Plan kombiniert technische FFmpeg-Bildwerte mit einer optionalen lokalen Objekterkennung und der Szenendauer. Ohne lokales Modell bleibt die nachvollziehbare Dauer-/Reihenfolge-Heuristik aktiv. Die Analyse ist keine allgemeine semantische Bildverständnis-KI. Für Vorschauen werden maximal 20 Szenen erzeugt; der Schnittplan wählt bis zu zehn davon aus.

#### Optionale lokale Objekterkennung

Für Personen, Fahrzeuge und weitere COCO-Objektklassen kann ein bereits vorhandenes YOLOv8-COCO-80-Modell im ONNX-Format verwendet werden. Es wird nichts heruntergeladen. Installiere ONNX Runtime und NumPy separat (`python -m pip install onnxruntime numpy`) und setze lokal in `.env`:

```dotenv
MONSTER_VISION_MODEL=/absoluter/pfad/zum/yolov8n-320.onnx
MONSTER_VISION_CPU_THREADS=1
```

Erwartet wird ein einzelner RGB-Eingang mit 320x320 Pixeln und ein YOLOv8-COCO-80-Ausgang (84 Werte pro Kandidat). Die Inferenz läuft ausschließlich über den CPU-Provider. Zum Schutz des Geräts gelten maximal 2 CPU-Threads, 8 analysierte Frames, 320x320 Pixel pro Frame, 20 Treffer pro Frame und 512 MiB Modellgröße. ONNX Runtime deaktiviert zusätzlich Speicher-Arena und Speicher-Pattern. Fehlen Modell, Runtime oder passende Modellstruktur, wird die Objekterkennung als nicht verfügbar markiert; die FFmpeg-Szenenanalyse und deren Offline-Fallback bleiben erhalten. Nach der Detektion vergibt ein konservativer IoU-/Geometrie-Tracker temporäre IDs (z. B. obj-001) innerhalb eines Szenenabschnitts. Die Szenenanalyse erstellt daraus eine begrenzte Tracking-Vorschau mit normalisierten Bounding-Boxes, Frame-Zeitstempeln, Box-Zentren, geglätteten Bewegungsvektoren und Geschwindigkeit. Die Szenen-Vorschaubilder werden mit FFmpeg an den erkannten Boxen um Richtungspfeile und normierte Geschwindigkeitswerte ergänzt. Zusätzlich rendert der Bot aus bis zu acht echten Quellframes eine kurze MP4-Zeitachse mit Boxen, temporären IDs, Richtungsmarkern und einer kompakten Geschwindigkeits-Spur; die ID-Zuordnung wird an Szenenschnitten zurückgesetzt. Die Vorschau ist auf 480×480 Pixel, zwei Bilder pro Sekunde, 2 MiB je Zwischenbild und 8 MiB Gesamtausgabe begrenzt. Ohne lokale Erkennung bleibt der normale Offline-Szenen-/Schnittpfad verfügbar und die optionale Zeitachse wird als nicht verfügbar ausgewiesen. Mehrdeutige oder schwache Treffer erscheinen rot als UNSICHER und erhalten keine belastbare Track-ID. Die TikTok-Hook-Auswahl gewichtet gemessene Bewegung und Tracking-Kontinuität nach der Zuverlässigkeit der Zuordnungen; der Schnittplan nennt die Messwerte und Unsicherheiten. Diese Werte sind Auswahlproxies, keine Objektidentifizierung oder semantische Qualitätsgarantie. Er hält höchstens 40 aktive Tracks und verwirft veraltete Tracks nach einem begrenzten Zeitfenster. Eine einfache konstante Bewegungsprognose extrapoliert Box-Zentren höchstens zwei Sekunden und maximal 0,25 Bildbreiten/-höhen; die Geschwindigkeit wird begrenzt und geglättet. Mehrdeutige Zuordnungen bei Überlappung werden abgelehnt. An jedem erkannten harten Szenenschnitt werden alle aktiven Tracks zurückgesetzt und neue IDs vergeben, damit ein Perspektivwechsel keine falsche Identität fortschreibt. Der Aufwand ist durch 8 Frames, 20 Treffer je Frame, 40 aktive Tracks und höchstens 6.400 Vergleiche begrenzt. FFmpeg-Decode und Filter laufen mit jeweils einem Thread; ONNX Runtime nutzt 1–2 CPU-Threads. Die Rohbilddaten bleiben bei maximal 2.457.600 Bytes und die Modell-Datei bei 512 MiB. Diese Eingabe- und Workload-Grenzen sind kein absoluter Betriebssystem-RSS-Speicherdeckel; der tatsächliche Runtime-Speicher hängt zusätzlich von Modell und Laufzeit ab. Bei stark veränderten Kamerawinkeln, verdeckten Objekten oder langen Abständen kann die Zuordnung abbrechen; es gibt keine Appearance-ReID, keine Identifizierung realer Personen und keine Garantie für Objektkonsistenz zwischen Szenen. Ein synthetischer FFmpeg-Test prüft den realen Decode-Pfad mit einem bewegten Testobjekt.

## TikTok-Untertitel

Sende bis zu fünf Sprachfassungen als Telegram-Dokumente mit .srt- oder .vtt-Endung (jeweils maximal 1 MiB und 500 Cues), bevor du das Video mit /analyze renderst. Unterstützt werden UTF-8/UTF-16, mehrzeilige Untertitel, WebVTT-Cue-Zeitstempel und Sprachcodes. Die Bot-Antwort enthält vor dem Rendern eine kompakte Textvorschau der ersten fünf Untertitel. Jede hochgeladene Sprache wird als eigene MP4-Variante ausgegeben; die Sprache wird über das aktive Profil ausgewählt, bevor die jeweilige Datei hochgeladen wird.

Mit /subtitles bold center word-pop de karaoke konfigurierst du Stil (tiktok, bold, minimal), Position (bottom, center, top), Animation (none, fade, pop, word-pop, word-fade, word-bounce), Sprache und Karaoke-Hervorhebung. Für eine normale Untertitelspur ersetze karaoke durch plain. Beispiel für Englisch: /subtitles tiktok bottom word-pop en karaoke, danach die englische SRT- oder VTT-Datei senden. WebVTT und SRT-Cue-Zeiten werden auf die ausgewählten Szenen abgebildet; Material aus verworfenen Szenen wird ausgelassen und Crossfade-Überlappungen werden eingerechnet. Karaoke-Hervorhebung verteilt die Cue-Zeit deterministisch auf Wörter anhand ihrer Zeichenlänge; ohne explizite Wortzeitmarken ist dies eine zeitliche Näherung, keine automatische Spracherkennung oder KI-Transkription.

Der Renderer erzeugt ASS selbst aus validierten SRT-/VTT-Inhalten; fremde ASS-Dateien oder frei definierte ASS-Filter werden nicht ausgeführt. Die ASS-Datei wird temporär erzeugt und nach erfolgreichem Rendern oder Abbruch entfernt. FFmpeg erhält nur einen lokal generierten ASS-Pfad; der MP4-Export behält die 45-MiB-Größenbegrenzung und atomare Veröffentlichung. Automatische KI-Übersetzung ist nicht enthalten: Für jede Sprache wird eine passende übersetzte Untertiteldatei benötigt.

### Lokale Worterkennung, Alignment und Korrektur

Optional kann ein bereits lokal gespeichertes faster-whisper-Modell verwendet werden. Installiere faster-whisper bei Bedarf separat und setze in der lokalen `.env` `MONSTER_WHISPER_MODEL=/absoluter/pfad/zum/lokalen/modellordner` sowie optional `MONSTER_WHISPER_CPU_THREADS=2` (zulässig: 1–4). Das Modell muss bereits auf dem Gerät vorhanden sein; der Bot lädt niemals Modelle herunter und kontaktiert keine externe KI-API. Die Verarbeitung läuft auf CPU mit INT8, ist auf 512 MiB Quelldatei, 2 GiB Modellordner, zehn Minuten Video und 1–4 CPU-Threads begrenzt und stoppt kooperativ zwischen erkannten Segmenten bei Abbruch. Die optionale Abhängigkeit ist absichtlich nicht Teil der Standardinstallation.

- `/subtitle-align de` erkennt Wörter lokal und exportiert eine WebVTT-Datei mit echten Audio-Wortzeitmarken. Wenn bereits eine Untertitelspur für dieselbe Sprache bereitliegt, werden deren Wörter monoton und konservativ an die erkannten Audio-Wörter ausgerichtet; nicht sicher zuordenbare Wörter erhalten keine erfundenen Zeitstempel.
- Der Wortspur-Export ist auf 500 Wörter/Cues begrenzt, passend zur sicheren ASS-Renderergrenze. Für längere Texte bitte in Abschnitte teilen.
- `/subtitle-preview 1.5` rendert bei 1,5 Sekunden ein echtes JPEG mit eingebrannten Untertiteln. Die Vorschau ist auf 2 MiB begrenzt und temporäre ASS-/Bilddateien werden aufgeräumt.
- `/subtitle-edit de 3 00:00:02.100 00:00:02.650 Korrigierter Text` ändert Cue 3. Die Datei wird validiert, atomar als SRT gespeichert und bei ungültigen oder überlappenden Zeiten nicht verändert.
- `/subtitles bold center word-pop de karaoke` steuert Stil und Wortanimation. Für Wortspuren nutzt der Renderer die tatsächlichen WebVTT-Cue-Zeiten statt der Zeichenlängen-Näherung.

Die automatische Worterkennung liefert Audio-Wortzeitmarken. Vorhandene Untertitel werden konservativ und monoton an erkannte Wörter angeglichen; das ist ein ASR-gestützter Wortzeitabgleich, kein separater akustischer CTC-/WhisperX-Forced-Alignment-Algorithmus. Unsichere Treffer werden ausgelassen und müssen manuell korrigiert werden. Bei abweichendem gesprochenem Text werden unsichere Treffer ausgelassen und müssen manuell korrigiert werden.


## Installation (Termux)

1. Python, Git und FFmpeg installieren.
2. Projektabhängigkeiten installieren: `python -m pip install -r requirements.txt`.
3. Eine lokale `.env` mit `TELEGRAM_BOT_TOKEN` anlegen.
4. Bot mit `python bot.py` starten.

Beispiel für die benötigten Umgebungsvariablen:

```dotenv
TELEGRAM_BOT_TOKEN=dein_telegram_bot_token
# Optional für Text-zu-Video:
AGNES_API_KEY=
# Externe Generierung bleibt standardmäßig gesperrt:
AGNES_ALLOW_PAID=false
```

Niemals echte Tokens oder API-Schlüssel committen oder in Issues/Chats posten.

## Kostenschutz

- Lokale FFmpeg-Bearbeitung benötigt keinen KI-API-Aufruf.
- Eine vorhandene `AGNES_API_KEY` allein löst keine externe Generierung aus.
- Text-zu-Video ist standardmäßig deaktiviert. Es muss zusätzlich ausdrücklich `AGNES_ALLOW_PAID=true` gesetzt werden.
- Vor der Freigabe müssen die aktuellen Anbieterpreise und ein eventuell vorhandenes Gratis-Kontingent geprüft werden. Ein API-Schlüssel bedeutet nicht automatisch kostenlose Nutzung.
- Das Projekt ruft für die GitHub-Qualitätsprüfungen keine OpenAI-API auf.

## Telegram-Befehle

- `/start` – Einstieg und Bedienhinweise
- `/status` – eigene Jobs und Zustellstatus
- `/health` – Laufzeitstatus der Worker, Datenbank und Speicherplatz
- `/analyze` – Szenenwechsel des zuletzt gesendeten Videos lokal analysieren und TikTok rendern
- `/subtitle-align [Sprache]` – lokale Whisper-Worterkennung und Alignment mit vorhandenen Untertiteln
- `/subtitle-preview [Sekunde]` – visuelle FFmpeg-Untertitelvorschau
- `/subtitle-edit SPRACHE NUMMER START ENDE TEXT` – Untertitel-Cue manuell korrigieren
- `/cancel` – laufenden/eigenen Auftrag abbrechen

## GitHub Actions

`AI VIDEO MONSTER CI` kompiliert Python-Dateien und führt Unit-Tests, echte FFmpeg-Renderprüfungen (720p/1080p inklusive SRT-Untertitel-Einbrennen) sowie Simulationen aus.

`Free Autonomous Quality Guard` läuft manuell oder alle sechs Stunden. Er ist absichtlich nur ein kostenloser, schlüsselloser Qualitätsprüfer: Er bearbeitet keinen Code, erstellt keine PRs und verwendet keine kostenpflichtige KI-API. GitHub Actions unterliegt den Nutzungsgrenzen des jeweiligen Kontos.

## Sicherheit und Betrieb

- `.env`, Datenbankdateien und erzeugte Videos gehören nicht ins Git-Repository.
- Jobs und Dateien werden über die projektinterne Datenbank-/Workerlogik verwaltet.
- Vor dem Einsatz auf einem produktiven Bot zuerst die CI-Prüfungen ausführen und einen Testauftrag mit einem unkritischen Video durchführen.

### Lokales whisper.cpp auf Termux (optional)

Neben faster-whisper unterstützt `/subtitle-align de cpp` ein lokal installiertes `whisper-cli` aus whisper.cpp. GGML-Modellpfad und Binary werden explizit über `MONSTER_WHISPER_CPP_MODEL` und optional `MONSTER_WHISPER_CPP_BIN` gesetzt; `MONSTER_WHISPER_BACKEND=cpp` wählt das Backend standardmäßig. Kein Modell wird automatisch geladen. Die CLI erzeugt Full-JSON (`-ojf`); Token-Zeitmarken in Millisekunden werden zu Wort-Cues zusammengeführt. Audio wird mit FFmpeg als Mono-16-kHz-WAV extrahiert, auf 10 Minuten/256 MiB begrenzt; Modelldatei höchstens 2 GiB, CPU-Threads 1–4 und CLI-Timeout höchstens 600 Sekunden. VAD wird nicht eingeschaltet, da Tokenzeiten mancher whisper.cpp-Versionen bei VAD auf einer komprimierten Timeline liegen können. Wenn CLI/Modell fehlen, nutze das faster-whisper-Backend oder vorhandene SRT/VTT-Dateien.
