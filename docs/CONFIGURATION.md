# Konfiguration

Alle Werte werden als Umgebungsvariablen aus der lokalen `.env` gelesen. Die Datei selbst darf nicht ins Repository eingecheckt werden.

| Variable | Pflicht | Standard | Zweck |
|---|---:|---|---|
| `TELEGRAM_BOT_TOKEN` | Ja | – | Telegram-Bot-Zugang |
| `AGNES_API_KEY` | Nein | leer | Authentifizierung für optionale Text-zu-Video-Generierung |
| `AGNES_ALLOW_PAID` | Nein | `false` | Zusätzliche ausdrückliche Freigabe externer Agnes-Generierung |

## Sicherer Standard

`AGNES_ALLOW_PAID` ist standardmäßig deaktiviert. Selbst wenn `AGNES_API_KEY` gesetzt ist, wird keine externe Text-zu-Video-Anfrage gestartet, solange die Freigabe fehlt.

Nur wenn du die Kostenbedingungen des Anbieters geprüft hast und externe Generierung ausdrücklich erlauben willst, setze lokal:

```dotenv
AGNES_ALLOW_PAID=true
```

Akzeptierte Freigabewerte: `1`, `true`, `yes`, `on` (Groß-/Kleinschreibung egal). Jeder andere oder fehlende Wert sperrt die externe Generierung.

**Wichtig:** Das ist kein Gratis-Modus und keine Preisprüfung. Die Freigabe kann kostenpflichtige API-Nutzung auslösen. Lokale FFmpeg-Bearbeitung bleibt auch ohne diese Freigabe verfügbar.

## Beispiel einer sicheren lokalen Konfiguration

```dotenv
TELEGRAM_BOT_TOKEN=dein_token
AGNES_ALLOW_PAID=false
```

Keine echten Schlüssel in Beispiel-Dateien, GitHub-Commits, Screenshots oder Support-Nachrichten eintragen.
