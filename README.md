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

## Das Einstellungsfenster

| Reiter | Einstellungen |
|---|---|
| **Kamera** | Webcam auswählen (Wechsel im laufenden Betrieb), Bild spiegeln, Grafikkarte für die KI |
| **Hintergrund** | echter Raum oder Hintergrundbild, Weichzeichnen und Stärke, Bild beim Zoomen mitbewegen, Bildersammlung: hinzufügen, auswählen, entfernen |
| **Zoom & Licht** | Auto-Zoom auf den Kopf, Zoomstärke, Nachführtempo, Licht verbessern, Zielhelligkeit, Stärke |
| **Logo** | anzeigen, Größe, Deckkraft, Logosammlung: hinzufügen, auswählen, entfernen |
| **Namensschild** | anzeigen, Liste der Namensschilder: neu, bearbeiten, auswählen, löschen |

**Logo und Namensschild platzieren:** in der Vorschau mit der Maus anfassen und verschieben.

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
