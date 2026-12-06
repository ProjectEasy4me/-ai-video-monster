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
- SRT-Untertitel mit sicherer ASS-Erzeugung, TikTok-Stilen, Positionen und Animationen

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

Das Ergebnis enthält Videodauer, Schwellenwert, erkannte Schnittzeitpunkte, Szenen-Intervalle und Vorschaubilder. Der TikTok-Plan wählt einen frühen, etwa 2,5 Sekunden langen Hook anhand einer transparenten Dauer-/Reihenfolge-Heuristik, danach weitere Szenen. Übergänge verwenden Video-Fades und Audio-Crossfades; das Ende erhält einen kurzen Fade-out. Die Hook-Heuristik versteht den Bildinhalt nicht semantisch. Es handelt sich um eine lokale technische Schnittanalyse, nicht um semantisches KI-Verständnis des Bildinhalts. Für die Telegram-Vorschauen werden maximal 20 Szenen erzeugt; der TikTok-Schnittplan wählt bis zu zehn davon aus.

## TikTok-Untertitel

Sende bis zu fünf Sprachfassungen als Telegram-Dokumente mit .srt- oder .vtt-Endung (jeweils maximal 1 MiB und 500 Cues), bevor du das Video mit /analyze renderst. Unterstützt werden UTF-8/UTF-16, mehrzeilige Untertitel, WebVTT-Cue-Zeitstempel und Sprachcodes. Die Bot-Antwort enthält vor dem Rendern eine kompakte Textvorschau der ersten fünf Untertitel. Jede hochgeladene Sprache wird als eigene MP4-Variante ausgegeben; die Sprache wird über das aktive Profil ausgewählt, bevor die jeweilige Datei hochgeladen wird.

Mit /subtitles bold center word-pop de karaoke konfigurierst du Stil (tiktok, bold, minimal), Position (bottom, center, top), Animation (none, fade, pop, word-pop), Sprache und Karaoke-Hervorhebung. Für eine normale Untertitelspur ersetze karaoke durch plain. Beispiel für Englisch: /subtitles tiktok bottom word-pop en karaoke, danach die englische SRT- oder VTT-Datei senden. WebVTT und SRT-Cue-Zeiten werden auf die ausgewählten Szenen abgebildet; Material aus verworfenen Szenen wird ausgelassen und Crossfade-Überlappungen werden eingerechnet. Karaoke-Hervorhebung verteilt die Cue-Zeit deterministisch auf Wörter anhand ihrer Zeichenlänge; ohne explizite Wortzeitmarken ist dies eine zeitliche Näherung, keine automatische Spracherkennung oder KI-Transkription.

Der Renderer erzeugt ASS selbst aus validierten SRT-/VTT-Inhalten; fremde ASS-Dateien oder frei definierte ASS-Filter werden nicht ausgeführt. Die ASS-Datei wird temporär erzeugt und nach erfolgreichem Rendern oder Abbruch entfernt. FFmpeg erhält nur einen lokal generierten ASS-Pfad; der MP4-Export behält die 45-MiB-Größenbegrenzung und atomare Veröffentlichung. Automatische KI-Übersetzung ist nicht enthalten: Für jede Sprache wird eine passende übersetzte Untertiteldatei benötigt.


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
- `/analyze` – Szenenwechsel des zuletzt gesendeten Videos lokal analysieren (optional mit Schwellenwert, z. B. `/analyze 0.45`)
- `/cancel` – laufenden/eigenen Auftrag abbrechen

## GitHub Actions

`AI VIDEO MONSTER CI` kompiliert Python-Dateien und führt Unit-Tests, echte FFmpeg-Renderprüfungen (720p/1080p inklusive SRT-Untertitel-Einbrennen) sowie Simulationen aus.

`Free Autonomous Quality Guard` läuft manuell oder alle sechs Stunden. Er ist absichtlich nur ein kostenloser, schlüsselloser Qualitätsprüfer: Er bearbeitet keinen Code, erstellt keine PRs und verwendet keine kostenpflichtige KI-API. GitHub Actions unterliegt den Nutzungsgrenzen des jeweiligen Kontos.

## Sicherheit und Betrieb

- `.env`, Datenbankdateien und erzeugte Videos gehören nicht ins Git-Repository.
- Jobs und Dateien werden über die projektinterne Datenbank-/Workerlogik verwaltet.
- Vor dem Einsatz auf einem produktiven Bot zuerst die CI-Prüfungen ausführen und einen Testauftrag mit einem unkritischen Video durchführen.
