# AI VIDEO MONSTER

Telegram-Bot für lokale Videobearbeitung mit FFmpeg und optionaler externer Text-zu-Video-Generierung.

## Aktueller Funktionsumfang

- Telegram-Upload von Videos und Bearbeitungsauftrag als Text
- Lokale Verarbeitung mit FFmpeg
- Job-Warteschlange mit Worker und separater Zustellung
- Statusabfrage über `/status`, Systemcheck über `/health`
- Begrenzte Wiederholungen, Abbruch- und Aufräumlogik
- Automatisierte Tests über GitHub Actions

Die tatsächlich unterstützten lokalen Prompt-Befehle stehen in [PROMPTS.md](PROMPTS.md). Noch nicht implementierte KI-Funktionen werden nicht als erfolgreich ausgegeben.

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
- `/cancel` – laufenden/eigenen Auftrag abbrechen

## GitHub Actions

`AI VIDEO MONSTER CI` kompiliert Python-Dateien und führt Unit-Tests sowie Simulationen aus.

`Free Autonomous Quality Guard` läuft manuell oder alle sechs Stunden. Er ist absichtlich nur ein kostenloser, schlüsselloser Qualitätsprüfer: Er bearbeitet keinen Code, erstellt keine PRs und verwendet keine kostenpflichtige KI-API. GitHub Actions unterliegt den Nutzungsgrenzen des jeweiligen Kontos.

## Sicherheit und Betrieb

- `.env`, Datenbankdateien und erzeugte Videos gehören nicht ins Git-Repository.
- Jobs und Dateien werden über die projektinterne Datenbank-/Workerlogik verwaltet.
- Vor dem Einsatz auf einem produktiven Bot zuerst die CI-Prüfungen ausführen und einen Testauftrag mit einem unkritischen Video durchführen.
