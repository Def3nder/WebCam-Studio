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

Beim ersten Mal die richtige Kamera finden:

```powershell
.venv\Scripts\python.exe -m webcam_studio --list-cameras
```

```powershell
.venv\Scripts\python.exe -m webcam_studio --camera 1
```

Passt die Nummer, trage sie in `config.json` bei `camera_index` ein (oder drücke im Vorschaufenster `s`).

In der Videokonferenz-App als Kamera **„OBS Virtual Camera“** auswählen.

## Tasten im Vorschaufenster

| Taste | Wirkung |
|---|---|
| `b` | Hintergrund weichzeichnen |
| `i` | Hintergrundbild (`background_image`) |
| `n` | Originalhintergrund |
| `z` | Auto-Zoom an/aus |
| `+` / `-` | stärker / schwächer zoomen |
| `l` | Licht verbessern an/aus |
| `o` | Logo an/aus |
| `t` | Namensschild an/aus |
| `s` | aktuelle Einstellungen in `config.json` speichern |
| `q` | beenden |

## Einstellungen (`config.json`)

- `background_image`: Pfad zu einem eigenen Hintergrundbild (JPG/PNG).
- `blur_strength`: Stärke der Unschärfe (z. B. 10–50).
- `autozoom_zoom` (0–100): wie eng auf den Kopf gezoomt wird. `autozoom_speed` (0–100): wie schnell nachgeführt wird.
- `light_target` (0–1): gewünschte Helligkeit, `light_strength` (0–1): wie stark aufgehellt wird.
- `logo_image`: PNG mit transparentem Hintergrund; `logo_position`: `top-left`, `top-right`, `bottom-left`, `bottom-right`.
- `nametag_name`, `nametag_title`, `nametag_position`: Namensschild.
- `dml_device_id`: Grafikkarte für die KI (`0`, `1`, …). Welche Nummer welche Karte ist und wie schnell sie ist,
  zeigt `--benchmark`.
- `preview`: `false` schaltet das Vorschaufenster ab.

## Geschwindigkeit

Gemessen mit 1280×720 und eingeschalteten Effekten:

| Grafikkarte | Bilder pro Sekunde |
|---|---|
| NVIDIA-Grafikkarte (Turing-Generation) | ca. 34–36 |
| Intel-Prozessorgrafik (UHD) | ca. 15–19 (kleinere Kameraauflösung hilft etwas) |

## Wie es funktioniert

1. Kamerabild holen (`app.py`).
2. **Freistellen** mit dem KI-Modell *Robust Video Matting* (`matting.py`), über DirectML auf der Grafikkarte.
   Das Modell merkt sich Informationen aus den vorherigen Bildern, dadurch flackern die Kanten kaum.
3. **Licht**: Die Helligkeit der Person wird gemessen und mit einer sanft nachgeführten Gammakurve angehoben (`effects.py`).
4. **Hintergrund**: weichzeichnen, ohne dass die Person in die Unschärfe „ausläuft“, oder durch ein Bild ersetzen.
5. **Auto-Zoom** (`framing.py`): Umriss der größten Person aus der Maske, Ausschnitt mit Kopffreiraum,
   Totzone gegen Wackeln und gleitender Durchschnitt für weiche Kamerafahrten.
6. Logo und Namensschild einblenden, Bild an die virtuelle Kamera senden.

Kamera/KI und Bildbearbeitung laufen parallel in zwei Threads.

## Lizenz

Der Code steht unter der [MIT-Lizenz](LICENSE).

Das KI-Modell ist nicht Teil dieses Repositorys. Es stammt aus
[Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting) und steht unter GPL-3.0.
