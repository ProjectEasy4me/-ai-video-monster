# AI VIDEO MONSTER – Prompt-Kurzanleitung

Diese Anleitung beschreibt die aktuell lokal unterstützten Bearbeitungen. Schreibe den gewünschten Edit nach dem Hochladen des Videos als normalen Text.

## Szenen-Analyse im Telegram-Bot

Sende ein Video und starte `/analyze`, um deutliche Bildwechsel lokal zu erkennen. Optional kannst du einen Empfindlichkeitswert angeben, zum Beispiel `/analyze 0.45` (erlaubt: `0.05` bis `0.95`, Standard: `0.30`). Die Antwort enthält Schnittzeitpunkte, eine nummerierte Liste aller Szenen-Intervalle mit Start-/Endzeiten, Vorschaubilder und einen chronologischen TikTok-Schnittvorschlag im Format 9:16 / 1080x1920 / 30 FPS. Die erste Szene wird als kurzer Hook vorgeschlagen, weitere Szenen als schnelle Beats. Die Analyse verbraucht keinen Agnes-Aufruf und lässt das Video für deinen anschließenden Bearbeitungs-Prompt vorgemerkt.

Die Erkennung basiert auf FFmpeg-Bildunterschieden. Zusätzlich markiert FFmpeg lokal überwiegend schwarze Bildintervalle; der TikTok-Schnittplan meidet Szenen, die zu mindestens 60 Prozent schwarz sind. Wenn alle Szenen dunkel sind (beispielsweise Nachtaufnahmen), bleibt die ursprüngliche Auswahl als Rückfall erhalten. Das ist eine technische Schwarzbild-Heuristik, keine semantische KI-Szenenerkennung und kann je nach Bewegung, Lichtwechsel und Bildinhalt auch visuell auffällige Wechsel melden, die kein tatsächlicher Schnitt sind. Die Vorschau-Erstellung ist auf 20 Szenen begrenzt. Aus den ausgewählten Szenen wird anschließend automatisch eine echte MP4-Datei im Format 720×1280 oder 1080×1920 / 30 FPS gerendert. Dauer (5–60 Sekunden), Szenenanzahl (1–10) und Auflösung (`auto`, `720p`, `1080p`) sind über `/analyze` konfigurierbar. `auto` wählt 1080p ab 512 MiB freiem Speicher, sonst 720p. Eine frühe Szene nahe 2,5 Sekunden wird als Hook bevorzugt. Video-Fades, Audio-Crossfades und ein finaler Fade-out glätten die Schnitte. und über Telegram zugestellt. Vor der Zustellung prüft der Export Auflösung, Laufzeit, Streams und eine maximale Dateigröße von 45 MiB. Bei Renderfehlern bleibt das Original erhalten und der Bot meldet den fehlgeschlagenen Export.
## Ausgabeformate und Auflösung

| Wunsch | Beispiel |
|---|---|
| Hochformat 9:16 | `Bitte als Hochformat 9:16 exportieren` |
| Querformat 16:9 | `Bitte als Querformat 16:9 exportieren` |
| Quadrat 1:1 | `Bitte quadratisch 1:1 exportieren` |
| Instagram-Feed 4:5 | `Bitte im Instagram Feed 4:5 exportieren` |
| Hochformat 3:4 | `Bitte im 3:4 Format exportieren` |
| Querformat 4:3 | `Bitte im klassischen Querformat 4:3 exportieren` |
| Querformat 3:2 | `Bitte im 3:2 Format exportieren` |
| Hochformat 2:3 | `Bitte im 2:3 Format exportieren` |
| 720p | `Bitte in 720p exportieren` |
| 1080p | `Bitte in 1080p Full HD exportieren` |

Die explizite Seitenverhältnis-Angabe hat Vorrang vor allgemeinen Begriffen wie „Querformat“. 720p skaliert das gewählte Seitenverhältnis proportional.

## Bildanpassung und Look

- **Ohne Beschnitt:** „Das ganze Video vollständig sichtbar einpassen.“
- **Balkenfarbe:** „Mit weißen Balken einpassen“, „mit grauen Balken“ oder „mit schwarzen Balken“.
- **Schwarz-Weiß:** „Bitte schwarz-weiß machen.“
- **Retro/Sepia:** „Gib dem Video einen Sepia-Retro-Look.“
- **Farbtemperatur:** „Mach den Look wärmer“ oder „Mach den Look kühler“.
- **Fahrzeug-Look:** „BMW M4 GTS cinematic edit“ oder „aggressiver Supercar-Look“. Das ist eine Farb-/Kontrastabstimmung, keine echte Karosserieänderung.
- **Drehen/Spiegeln:** Beschreibe die gewünschte Drehung oder horizontale/vertikale Spiegelung ausdrücklich. Kombinierte 180-Grad-Drehungen und Spiegelachsen werden mathematisch vereinfacht, damit doppelte Spiegelungen sich korrekt aufheben.
- **Ein-/Ausblenden:** „Video langsam einblenden“ oder „Video ausblenden“.
- **Bildrate:** Unterstützt werden 24, 30 oder 60 FPS.

## Schnitt und Audio

- **Schneiden:** „Schneide von Sekunde 5 bis Sekunde 20.“
- **Tempo:** „Zeitlupe“ oder „doppelte Geschwindigkeit“.
- **Ton entfernen:** „Ton entfernen.“
- **Lautstärke:** „Ton auf 80 Prozent setzen“, „Musik auf 80 %“, „Hintergrundmusik auf 70 %“, „Musiklautstärke auf 80 %“ oder „Music Volume to 120 percent“.
- **Lautstärkegrenzen:** Explizite Werte von 0 bis 200 Prozent sind erlaubt; 0 Prozent bedeutet stumm. Dezimalwerte und Werte außerhalb dieses Bereichs werden abgewiesen. Unterschiedliche Prozentwerte oder eine gleichzeitige relative Änderung („lauter/leiser“) sind widersprüchlich.
- **Normalisieren:** „Ton normalisieren.“ Bei kombinierter Pegeländerung und Normalisierung wird der Lautstärkefilter vor `loudnorm` ausgeführt, damit das EBU-R128-Ziel nicht nachträglich verfälscht wird. Verneinungen wie „Ton nicht normalisieren“, „Don't normalize audio“, „No loudness normalization“ und „Ohne Normalisierung“ verhindern das Aktivieren des Filters.
- **Rauschminderung:** „Hintergrundrauschen reduzieren“, „Rauschen entfernen“ oder „noise reduction“. Verneinungen wie „Rauschen nicht entfernen“, „Don't reduce background noise“, „No noise reduction“ und „Ohne Rauschunterdrückung“ aktivieren den Filter ausdrücklich nicht.
- **Dezenter Echo-/Hall-Effekt:** „leichter Hall“, „dezenter Hall“, „sanfter Echo“, „subtle reverb“ oder „light reverb“. Es wird ein festes, zurückhaltendes Echo-Preset verwendet.
- **Telefonklang:** „Telefonfilter“, „Telefon-Effekt“, „Telefonstimme“ oder „telephone effect“. Das feste EQ-Preset begrenzt den Frequenzbereich auf 300–3400 Hz; es ist kein KI-Stimmenfilter.
- **Sprachverständlichkeit:** „Stimme klarer“, „Dialog verständlicher“ oder „make speech clearer“. Verneinungen wie „Stimme nicht klarer machen“ aktivieren das Preset nicht.
  Eine ausdrücklich angeforderte Höhenkorrektur ersetzt dabei die Höhenanhebung des Sprach-Presets; der Hochpass zur Reduktion tiefer Störgeräusche bleibt erhalten.
- **Bass/Höhen:** „Bass verstärken“, „weniger Bass“, „Höhen verstärken“ oder „weniger Höhen“. Verneinungen wie „Bass nicht verstärken“, „Keinen Bass-Boost“, „Ohne Bassanhebung“, „Bass bitte unverändert lassen“, „Keine Höhenanhebung“, „Ohne Höhenabsenkung“, „Don't boost the bass“ und „Do not change the highs“ lösen keine entsprechende EQ-Korrektur aus. Eine ausdrücklich gewünschte Gegenrichtung bleibt dabei möglich, etwa „Bass nicht verstärken, sondern reduzieren“. Die Bass- und Höhenrichtungen werden getrennt ausgewertet; ein Ausschluss blockiert also nicht die ausdrücklich gewünschte Gegenrichtung.
- **Audio aus-/einblenden:** „Ton langsam einblenden“ oder „Ton ausblenden“.
- **Musik über die ganze Timeline wiederholen:** Sende eine kurze Musikdatei mit der Beschriftung `music loop=true`. Optional kannst du wie gewohnt `start=`, `source=`, `duration=`, `gain=`, `fadein=` und `fadeout=` setzen. Wiederholung ist nur für Musik-Layer verfügbar; Voice-over und SFX bleiben einmalige Clips.

## Noch nicht verfügbar

Die folgenden Wünsche werden erkannt und als nicht verfügbar gemeldet, statt eine scheinbar fertige Bearbeitung vorzutäuschen: generierte Hintergrundmusik und Soundeffekte, Voice-over, automatische Untertitel und Übersetzungen, KI-Videoverlängerung, automatische Varianten, TikTok-Trendanalyse, Szenenübergänge, KI-Stabilisierung, KI-Upscaling, Objekt-/Personen-Tracking und KI-Zwischenbildberechnung.

Echte Objekt-/Karosserieänderungen und Hintergrundersetzung sind ebenfalls keine derzeit implementierten lokalen FFmpeg-Effekte. Der Fahrzeug-Look verändert nur die Farb- und Kontrastwirkung.

## Text-zu-Video

Text-zu-Video benötigt eine eingerichtete `AGNES_API_KEY` und die ausdrückliche lokale Freigabe `AGNES_ALLOW_PAID=true`. Standardmäßig ist externe Generierung aus Kostenschutz deaktiviert – auch wenn ein API-Schlüssel vorhanden ist. Die Freigabe ist kein Gratis-Modus; prüfe vorher die Anbieterbedingungen. Ohne diese Freigabe bleibt lokale Videobearbeitung verfügbar.

### Zeitraffer und Video-Fades

Video-Fade-in und Fade-out werden nach der Geschwindigkeitsanpassung angewendet. Dadurch beziehen sich Startzeitpunkt und Dauer auf die tatsächliche Ausgabelaufzeit und ein Fade-out endet auch bei Zeitraffer am Clip-Ende.


### Audio bei Encoder-Fallback

Die Audio-Geschwindigkeitsfilter werden für jeden Render-Versuch aus einer unveränderten Filterliste aufgebaut. Ein Wechsel vom Hardware- zum Software-Encoder darf die Tonspur deshalb nicht versehentlich mehrfach beschleunigen.


### Automatische Dauerprüfung nach Schnitt und Zeitraffer

Bei Render-Aufträgen mit Schnitt oder Geschwindigkeitsänderung wird die erwartete Ausgabelänge aus Quelldauer, Schnittbereich und Wiedergabegeschwindigkeit berechnet. ffprobe prüft anschließend die fertige Datei mit einer kleinen Toleranz für Container- und Audio-Zeitstempel. Ein Render mit deutlich falscher Länge wird verworfen und nicht ausgeliefert.


### Prüfung der Audio-Entfernung

Wenn ein Auftrag das Entfernen der Tonspur verlangt, kontrolliert die Render-Nachprüfung die tatsächlichen ffprobe-Streams. Eine Datei, die trotz dieser Anforderung noch eine Audiospur enthält, wird nicht als erfolgreiches Ergebnis ausgeliefert.


### Audio-Spur im Renderer absichern

Die Render-Schnittstelle kann jetzt optional die erwartete Audio-Spur vorgegeben bekommen. Wenn ein Eingabeclip Ton enthält und dieser nicht entfernt werden soll, muss die fertige Datei weiterhin eine Audiospur enthalten. Bei ausdrücklich stummen Ausgaben darf keine Audiospur auftauchen. Die Prüfung findet vor der Freigabe der temporären Datei statt; ungültige Ergebnisse werden verworfen.

 
### Validierung von Audio-Metadaten

Die Medienprüfung liest zusätzlich Sample-Rate, Kanalanzahl und Kanal-Layout aus ffprobe. Vorhandene Audio-Metadaten werden auf plausible Typen und positive Werte geprüft; beschädigte oder widersprüchliche Angaben brechen die Verarbeitung kontrolliert ab.

 
### Audio-/Video-Laufzeitabgleich

Wenn ffprobe eine eigene Laufzeit für eine Audio-Ausgabespur meldet, wird sie mit der gesamten Videolaufzeit verglichen. Stark verkürzte oder abweichende Tonspuren werden vor der Veröffentlichung verworfen; kleine Container-/AAC-Abweichungen bleiben innerhalb einer begrenzten Toleranz zulässig.

### Laufzeitprüfung der Video-Ausgabespur

Zusätzlich zur Container-Laufzeit prüft der Renderer jetzt auch die von ffprobe gemeldete Laufzeit jeder Video-Ausgabespur. So wird ein Clip verworfen, wenn die Datei insgesamt plausibel lang erscheint, der eigentliche Bildstream aber deutlich früher endet. Kleine Zeitstempelabweichungen durch Multiplexing bleiben innerhalb derselben begrenzten Toleranz erlaubt.

### Eindeutige Video-Ausgabespur und sichere Ersetzung

Der Renderer erwartet genau eine Video-Ausgabespur, passend zur expliziten FFmpeg-Zuordnung der Hauptbildspur. Mehrere oder fehlende Bildspuren führen zum Abbruch. Bei einer fehlgeschlagenen Nachprüfung bleibt eine bereits vorhandene Zieldatei unverändert; temporäre Render-Artefakte werden entfernt.


### Retry-After bei Agnes-Statusabfragen

Wenn Agnes bei einer temporären Statusabfrage einen `Retry-After`-Header sendet, berücksichtigt der Polling-Loop die Wartezeit. Sowohl Sekundenangaben als auch HTTP-Datumswerte werden unterstützt; die Wartezeit wird auf 1 bis 60 Sekunden begrenzt und bleibt dem bestehenden Gesamtzeitlimit untergeordnet. Fehlt der Header oder ist er ungültig, gilt das normale Polling-Intervall.
### Agnes-Statusabfragen bei temporären HTTP-Fehlern

Vorübergehende HTTP-Fehler (408, 429 und 5xx) während der Statusabfrage starten die Videogenerierung nicht erneut. Der bereits erstellte Anbieterauftrag wird innerhalb des bestehenden Zeitlimits weiter abgefragt. Dadurch werden unnötige doppelte Generierungsaufträge und mögliche doppelte Kosten vermieden. Nicht vorübergehende HTTP-Fehler werden weiterhin nicht automatisch wiederholt.


### Agnes-Gesamtzeitlimit ab Auftragserstellung

Das konfigurierte Zeitlimit umfasst jetzt auch das Absenden des Text-zu-Video-Auftrags. Bereits die initiale API-Anfrage erhält ein begrenztes Netzwerk-Timeout; dauert die Erstellung zu lange, wird danach keine weitere Statusabfrage gestartet. Die Zeitmessung beginnt vor dem ersten API-Aufruf und gilt durchgehend bis zum Ende der Generierung.


### Agnes-Ausgabe mit genau einer Videospur

Text-zu-Video akzeptiert ein generiertes Artefakt nur mit genau einem Videostream. Dateien mit fehlendem oder mehreren Videostreams werden abgewiesen; das unbrauchbare Artefakt wird beim Fehlerpfad entfernt, bevor der Job zur Auslieferung gelangt.


### Frühe Dateitypprüfung beim Agnes-Download

Der Download prüft den deklarierten MIME-Typ bereits vor dem Lesen des Antwortinhalts. Explizit nicht passende Typen wie PDF, ZIP, Bilder oder Audio werden sofort verworfen, statt bis zu 512 MB unnötig herunterzuladen. Video-MIME-Typen sowie übliche generische CDN-Binärtypen bleiben zulässig; die anschließende FFprobe-Prüfung bleibt weiterhin erforderlich.


### Prüfung des generierten Seitenverhältnisses

Nach dem Agnes-Download vergleicht die Qualitätsprüfung die tatsächlichen ffprobe-Bilddimensionen mit dem angeforderten Seitenverhältnis (9:16, 16:9 oder 1:1). Eine Abweichung von mehr als zwei Prozent führt zum Abbruch; das fehlerhafte Artefakt wird entfernt und nicht ausgeliefert. So wird verhindert, dass ein Querformat-Clip stillschweigend als Hochformat-Auftrag akzeptiert wird.


### Bildratenprüfung für generierte Videos

Wenn FFprobe eine durchschnittliche Bildrate ausweist, wird sie als rationale Zahl ausgewertet (zum Beispiel 24/1 oder 24000/1001). Ungültige, nicht endliche, unter 1 FPS oder über 120 FPS liegende Werte führen zum Abbruch. Fehlende optionale Bildraten-Metadaten bleiben kompatibel; die übrigen Prüfungen von Videodauer, Dimensionen und Seitenverhältnis gelten weiterhin.


### Vollständige HTTP-Antwort beim Agnes-Video-Download

Der Video-Download akzeptiert nur HTTP 200. Eine partielle HTTP-206-Antwort wird bereits vor dem Lesen des Bodys verworfen, da ohne angeforderte Byte-Range kein vollständiges Video garantiert ist. So kann auch eine in sich konsistente, aber nur teilweise gelieferte Datei nicht versehentlich als fertiges Artefakt veröffentlicht werden.


### Eindeutiger MIME-Typ bei Agnes-Downloads

Der Download weist Antworten mit mehrfach vorhandenen Content-Type-Headern zurück. So kann eine widersprüchliche MIME-Deklaration nicht je nach HTTP-Parser unterschiedlich interpretiert werden und die frühe Prüfung auf Videodaten umgehen. Die Ablehnung erfolgt vor dem Lesen des Antwortinhalts.

### Eindeutige Content-Encoding-Angaben bei Agnes-Downloads

Der Agnes-Video-Download akzeptiert nur fehlende oder explizit auf `identity` gesetzte Content-Encoding-Angaben. Komprimierte oder unbekannte HTTP-Repräsentationen werden vor dem Lesen des Bodys abgewiesen, weil urllib diese Inhalte nicht automatisch in die ursprünglichen Mediabytes zurückwandelt. Mehrfach vorhandene Content-Encoding-Header werden ebenfalls abgelehnt; dadurch gelangen keine unerwartet komprimierten Daten in die anschließende Medienprüfung.

### Abbruch während der Versand-Komprimierungsprüfung

Wird ein Versandauftrag während der ffprobe-Prüfung einer komprimierten MP4 abgebrochen, beendet der Delivery Worker den gestarteten ffprobe-Prozess kontrolliert (mit begrenzter Wartezeit und anschließendem Kill-Fallback). Die temporäre Komprimierungskopie wird danach weiterhin entfernt. So bleiben bei Bot-Shutdown oder Worker-Abbruch keine verwaisten Prüfprozesse zurück.

### Bildraten- und Audioformatprüfung der gerenderten Videos
Die Bildratenprüfung verwendet eine einheitliche Toleranz von maximal 2 Prozent beziehungsweise mindestens 0,5 FPS; kleine Zeitstempel-/Rationalisierungsabweichungen werden damit akzeptiert, deutlich falsche Bildraten nicht. Die vorhandene Audiospur wird zusätzlich auf die vom Renderer angeforderte Samplerate von 48.000 Hz geprüft, sofern FFprobe diesen Wert meldet. Abweichende Sampleraten werden vor der Veröffentlichung verworfen.

### Bildratenprüfung der gerenderten Videos

FFprobe-Bildraten werden auf gültige rationale Werte geprüft; `0/0` bleibt bei Eingabequellen als Kennzeichnung für eine unbekannte Bildrate zulässig. Nach dem Rendering wird eine vorhandene durchschnittliche Bildrate mit dem angeforderten FPS-Ziel verglichen. Abweichungen außerhalb der Toleranz von maximal 2 Prozent beziehungsweise mindestens 0,5 FPS verwerfen das Artefakt, bevor es als fertige Ausgabe veröffentlicht wird.

### Einheitliches Beenden von FFmpeg- und ffprobe-Unterprozessen
Der lokale Rendering-Pfad nutzt denselben Schutz: FFmpeg- und ffprobe-Zeitüberschreitungen fordern zuerst ein reguläres Beenden an und greifen erst nach fünf Sekunden zum Kill-Fallback. Auch beim mehrfachen Abbruch bleibt das Einsammeln des Kindprozesses abgeschirmt; die ursprüngliche Timeout- oder Cancellation-Meldung wird erst nach abgeschlossener Bereinigung weitergegeben.

Auch Zeitüberschreitungen bei FFmpeg und ffprobe verwenden denselben abgesicherten Bereinigungspfad wie ein Bot-Shutdown. Ein Timeout beendet den Prozess kontrolliert, sammelt ihn ein und entfernt danach das unvollständige Komprimierungsartefakt; ein weiterer Abbruch kann die Prozessbereinigung nicht unterbrechen.

Auch wiederholte Abbruchsignale unterbrechen diese Aufräumphase nicht: Der eigentliche Wait-/Reap-Vorgang läuft abgeschirmt weiter. Erst nachdem der Kindprozess beendet und eingesammelt wurde, wird die Cancellation an den Worker zurückgegeben. Dadurch kann auch ein zweiter Shutdown-Impuls keinen verwaisten FFmpeg- oder ffprobe-Prozess hinterlassen.


FFmpeg und ffprobe verwenden beim Abbruch denselben Shutdown-Pfad: Zuerst wird ein reguläres Beenden angefordert und bis zu fünf Sekunden auf das Ende gewartet. Reagiert der Prozess nicht, wird er beendet und anschließend vollständig eingesammelt. Ist er bereits beendet, wird sein Exit-Status trotzdem eingesammelt. Das verhindert verwaiste Unterprozesse und hält die temporären Versanddateien sauber.


### Eindeutige Hauptbildspur bei Eingabevideos

Bei Eingabevideos wird jetzt genau eine aktive Videospur verlangt. Eingebettete Cover-/Thumbnail-Bilder (FFprobe `attached_pic`) werden dabei ignoriert. Dateien mit mehreren echten Videospuren werden abgewiesen, statt stillschweigend nur die erste Kameraperspektive zu bearbeiten. So bleibt die Auswahl der Bildquelle eindeutig und reproduzierbar.


Auch bei Agnes-generierten Ausgaben werden eingebettete Coverbilder anhand von FFprobe `disposition.attached_pic` ignoriert. Die Prüfung unterscheidet damit echte bewegte Videospuren von statischen Coverbildern und akzeptiert die gängigen numerischen, booleschen und textuellen FFprobe-Darstellungen des Flags.
