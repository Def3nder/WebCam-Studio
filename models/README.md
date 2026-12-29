# KI-Modell

Das Modell wird nicht im Git-Repository gespeichert. Es gehört als `rvm_mobilenetv3_fp32.onnx` in diesen Ordner.

- Quelle: https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx
- Größe: 14.975.696 Bytes
- SHA-256: `88d4531297118f595bf2fd60f6f566aec2e559393802d1f436c380f0cbbd2828`
- Lizenz: GPL-3.0 (Robust Video Matting)

Herunterladen:

```powershell
Invoke-WebRequest https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx -OutFile E:\Code\webcam-studio\models\rvm_mobilenetv3_fp32.onnx
```

## Große Variante (optional): ResNet50

Liegt zusätzlich `rvm_resnet50_fp32.onnx` in diesem Ordner, bietet das Programm neben **RVM mobile** auch
**RVM Res** an. Es ist langsamer und braucht eine kräftige Grafikkarte.

- Quelle: https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_resnet50_fp32.onnx
- Größe: 107.479.165 Bytes
- SHA-256: `25db300fcb6ee27f941a1b52c97856e8d1f13c7f35817f81a612f89af0e8a85c`
- Lizenz: GPL-3.0 (Robust Video Matting)

Herunterladen, im Projektordner:

```powershell
Invoke-WebRequest https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_resnet50_fp32.onnx -OutFile models\rvm_resnet50_fp32.onnx
```

## Weitere Modelle (optional): `models/smdnn/`

Dieser Ordner gehört nicht zum Projekt. Eigene Freistellungsmodelle werden angeboten, wenn sie so heißen:

`<Größe>[-ohne-stuhl][-raum].onnx`, zum Beispiel `240.onnx`, `360-ohne-stuhl.onnx`, `gross-360-raum.onnx`

- `-ohne-stuhl`: ein Stuhl zählt zum Hintergrund
- `-raum`: vergleicht mit einem Bild des leeren Raums

Technisch erwartet: Eingang `image` (1 × 3 × Höhe × Breite, RGB, 0 bis 1, feste Größe), Ausgang `mask`
(1 × 1 × Höhe × Breite, 0 bis 1). Modelle mit 6 Kanälen bekommen in den letzten dreien das Raumbild.

Alle `.onnx`-Dateien sind von Git ausgeschlossen. Beachte die Lizenz der Modelle, die du verwendest.
