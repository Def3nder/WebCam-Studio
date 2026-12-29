# Webcam Studio

Virtuelle Webcam für Windows 11: stellt dich per KI frei, zeichnet den Hintergrund weich oder ersetzt ihn,
zoomt automatisch auf Kopf und Schultern, hellt dich auf und blendet Logo und Namensschild ein.
Das Ergebnis erscheint in Teams, Zoom & Co. als Kamera **„OBS Virtual Camera“**.

## Voraussetzungen

- Windows 11
- Python 3.12
- [OBS Studio](https://obsproject.com/) (stellt die virtuelle Kamera bereit; OBS selbst muss nicht laufen)
- eine Grafikkarte mit DirectML-Unterstützung (NVIDIA, Intel oder AMD); ohne Grafikkarte läuft es langsamer auf der CPU

## Einrichten

Im Projektordner:

```powershell
py -3.12 -m venv .venv; .venv\Scripts\python.exe -m pip install -r requirements.txt
```

Dann das KI-Modell herunterladen, wie in [models/README.md](models/README.md) beschrieben.

## Starten

```powershell
.venv\Scripts\python.exe -m webcam_studio
```

Es öffnet sich das Einstellungsfenster mit einer Live-Vorschau. In der Videokonferenz-App wählst du als Kamera
**„OBS Virtual Camera“**. Alle Änderungen gelten sofort und werden automatisch gespeichert.

Beim ersten Start wird `config.json` aus der Vorlage `example-config.json` angelegt. `config.json` enthält
deine persönlichen Einstellungen (Name, Bilder) und wird nicht ins Git-Repository übernommen.

## Das Fenster

Links die große Live-Vorschau, rechts die Seitenleiste.

**In und unter der Vorschau**

- Mit der Maus über dem Video erscheinen die Schalter: oben links **Kompaktansicht**, **Spiegeln** und
  **Licht**; links der Zoomregler mit **A** (Auto-Zoom an/aus). „+“ und „−“ ändern die Stärke schrittweise.
- **Logo und Namensschild:** Ein Klick schaltet aus; an ihrer Stelle erscheint (nur solange die Maus über dem
  Video ist) ein Platzhalter, ein Klick darauf schaltet wieder ein. Ziehen verschiebt, das **Mausrad** darüber
  vergrößert oder verkleinert.
- Unter dem Video: **Pause** friert das Bild ein: Vorschau und virtuelle Kamera zeigen das Standbild, bis du
  weiterschaltest. Hintergrund, Logo und Namensschild lassen sich dabei noch ändern.
- **Hintergrundbild zurechtrücken:** Mausrad auf einer freien Fläche holt es näher heran (bis 4×), Ziehen
  verschiebt es. Jedes Bild merkt sich seinen Ausschnitt.
  Der Kamera-Zoom ändert den Bild-Zoom nicht; beide werden unabhängig voneinander eingestellt.
  Mit **Bild mit Bewegungen mitführen** wandert das Bild mit, wenn sich der Kamera-Ausschnitt bewegt
  (Auto-Zoom oder Verschieben mit Strg), aber nur
  so weit, dass nie eine Bildkante sichtbar wird. Den Spielraum dafür gibt der Bild-Zoom (anfangs 1,25×).
- **Kamerabild zurechtrücken:** dasselbe mit gedrückter **Strg**-Taste (ohne Hintergrundbild auch ohne Strg).
  Der Auto-Zoom bleibt an und folgt dir nur innerhalb dieses Ausschnitts; während du ihn einstellst (und kurz
  danach), siehst du ihn ganz. Im Reiter **Bild** setzt je ein Knopf Kamera- und Hintergrundbild zurück.
- Strg+S speichert das aktuelle Bild als PNG.
- Esc verlässt die Kompaktansicht.

**Seitenleiste**

| Reiter | Einstellungen |
|---|---|
| **Hintergrund** | Weichzeichnen und Stärke; Kacheln: „Original“ (echter Raum) oder eigenes Bild; „+“ fügt Bilder hinzu, „×“ entfernt sie |
| **Elemente** | Logo (Sammlung, Größe, Deckkraft) und Namensschilder (Liste, neu, bearbeiten, löschen) |
| **Bild** | Spiegeln, Auto-Zoom mit Stärke und Nachführtempo, Licht mit Zielhelligkeit und Stärke |
| **Kamera** | Auswahl der Webcam, Kameraauflösung, Bildrate, Ausgabeauflösung, KI-Modell (wenn weitere vorhanden sind, siehe unten), Grafikkarte für die KI oder „Keine“ (dann rechnet der Prozessor) |

**KI-Modell:** Mitgeliefert wird keins; RVM lädst du beim Einrichten herunter. Zur Wahl stehen
**RVM mobile** (schnell), **RVM Res** (die große Variante, falls geladen) und **SMDNN** (falls passende Dateien in
`models/smdnn/` liegen). Darunter wählst du die **Größe**: Mehr zeichnet Haare und Kanten feiner und kostet mehr
Rechenzeit. Bei SMDNN richten sich Größe, **Stuhl entfernen** und **Raumabgleich** nach den vorhandenen Dateien. Wie sie heißen müssen, steht in
[models/README.md](models/README.md).

**Raumabgleich:** Das Modell vergleicht das Kamerabild mit deinem leeren Raum. Dafür nimmst du einmal ein
**Raumbild** auf; bis dahin arbeitet das Modell ohne den Abgleich. Nach dem Klick hast du 10 Sekunden, um aus dem Bild zu gehen; ein Ton meldet, dass
die Aufnahme fertig ist. Das Bild liegt nur auf deinem Rechner (`raumbild.png`, von Git ausgeschlossen). Nimm es neu
auf, wenn du die Kamera umstellst oder sich der Raum deutlich ändert.

Gespiegelt wird nur das Kamerabild; Hintergrundbild, Logo und Namensschild bleiben lesbar. Viele
Videokonferenz-Apps spiegeln deine eigene Vorschau ohnehin, die anderen Teilnehmer sehen dich ungespiegelt.

## Weitere Befehle

| Befehl | Wirkung |
|---|---|
| `.venv\Scripts\python.exe -m webcam_studio --headless` | ohne Fenster, nur virtuelle Kamera (beenden mit Strg+C) |
| `.venv\Scripts\python.exe -m webcam_studio --list-cameras` | Kameras mit Nummer anzeigen |
| `.venv\Scripts\python.exe -m webcam_studio --benchmark` | KI-Geschwindigkeit je Grafikkarte messen |

## Einstellungen in `config.json`

Normalerweise änderst du alles im Fenster. Diese Werte gibt es nur in der Datei:

- `camera_width`, `camera_height`, `fps`: angeforderte Kameraauflösung und Bildrate.
- `camera_backend`: Standard ist `msmf`. Für hohe Bildraten kann `dshow` mit MJPEG helfen.
  Die Kameranummern können abweichen. Mit `python -m webcam_studio --camera-backend dshow --list-cameras`
  die Nummer ermitteln (benötigt FFmpeg im PATH), dann z. B. für Kamera 2 mit
  `python -m webcam_studio --camera-backend dshow --camera 2 --check-camera` die Bildrate messen.
  Für den Livebetrieb denselben Befehl ohne `--check-camera` verwenden.
- `output_width`, `output_height`: Größe des Bildes für die virtuelle Kamera.
- `virtual_camera`: `false` schaltet die Ausgabe an die virtuelle Kamera ab.
- `matting_height`: Auflösung, in der die KI die Person erkennt (Standard 360; `0` = volle Kameraauflösung).
  Die Person selbst bleibt immer in voller Auflösung scharf.

Pfade kannst du ganz normal im Windows-Format eintragen, z. B. `"C:\Bilder\hintergrund.jpg"` oder
`"\\server\freigabe\logo.png"`. Schrägstriche (`"C:/Bilder/hintergrund.jpg"`) und doppelte Backslashes
(`"C:\\Bilder\\hintergrund.jpg"`) funktionieren ebenfalls.
Einstellungen älterer Versionen werden beim Laden automatisch übernommen.

## Geschwindigkeit

Gemessen mit einer echten Webcam (1280×720, 30 Bilder/s) und virtueller Kamera:

| Grafikkarte | Bilder pro Sekunde |
|---|---|
| NVIDIA-Grafikkarte (Turing-Generation) | ca. 22–29 |

Die Statuszeile zeigt getrennt, wie viele Bilder die Kamera liefert und wie viele ausgegeben werden.
Liefert die Kamera deutlich weniger als 30, hilft meist mehr Licht (Webcams belichten im Dunkeln länger)
oder das Beenden anderer Programme, die dieselbe Kamera benutzen.

Kamerazugriff über Media Foundation: Mehrere Programme können sich die Kamera teilen.

## Wie es funktioniert

1. Kamerabild holen (`cameras.py`).
2. **Freistellen** mit dem KI-Modell *Robust Video Matting* (`matting.py`), über DirectML auf der Grafikkarte,
   in reduzierter Auflösung (`matting_height`). Die Maske wird auf volle Größe gestreckt.
   Das Modell merkt sich Informationen aus den vorherigen Bildern, dadurch flackern die Kanten kaum.
3. **Licht**: Die Helligkeit der Person wird gemessen und mit einer sanft nachgeführten Gammakurve angehoben (`effects.py`).
4. **Hintergrund**: weichzeichnen, ohne dass die Person in die Unschärfe „ausläuft“, oder durch ein Bild ersetzen.
5. **Auto-Zoom** (`framing.py`): Umriss der größten Person aus der Maske, Ausschnitt mit Kopffreiraum,
   Totzone gegen Wackeln und gleitender Durchschnitt für weiche Kamerafahrten.
6. Logo und Namensschild einblenden, Bild an die virtuelle Kamera senden (`engine.py`).

Kamera, KI und Bildbearbeitung laufen parallel in drei Threads (`engine.py`); die KI arbeitet immer mit dem
neuesten Kamerabild. Das Fenster (`gui.py`) liest nur das fertige Bild und ändert die Einstellungen.

## Lizenz

Der Code steht unter der [MIT-Lizenz](LICENSE).

Das KI-Modell ist nicht Teil dieses Repositorys. Es stammt aus
[Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting) und steht unter GPL-3.0.
