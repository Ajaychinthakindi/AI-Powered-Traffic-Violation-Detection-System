# AI-Powered Traffic Violation Detection System

Sentinel is a local web dashboard for traffic video analysis and operator review. It detects common road users, highlights candidate violations, extracts plate text when OCR can read it, and keeps an exportable review queue.

## Features

- Live webcam analysis and still-image analysis in a browser dashboard.
- YOLO object detection for people, motorcycles, cars, buses, trucks, and traffic lights.
- Triple-riding candidates when three or more person detections overlap a motorcycle.
- Signal-jumping candidates when a tracked vehicle crosses the configurable stop line while a detected signal looks red.
- Optional custom helmet model for no-helmet classification.
- EasyOCR plate-text extraction, with optional custom plate-detection weights for better plate localization.
- Evidence crops, confidence scores, event confirmation/dismissal, and CSV export.
- Persistent, local SQLite history searchable by number plate, including confirmed violation counts and operator-entered challan records.
- Runs on the local machine; camera frames are sent to the local Flask server.

## Run locally (Windows PowerShell)

1. Install Python 3.10 or newer.
2. Open PowerShell in this folder and run (Python 3.10–3.13 recommended for the PyTorch/Ultralytics stack):

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   python app.py
   ```

3. Visit [http://127.0.0.1:5000](http://127.0.0.1:5000). The first analysis downloads the small `yolo11n.pt` general-purpose model. Allow camera access in the browser to use live mode.

The EasyOCR reader initializes when the first frame is analyzed and may take a little while on CPU. OCR searches for an Indian-style registration pattern. Use a plate detector for more reliable localization, especially with distant or angled plates.

Image uploads are decoded with Pillow (including EXIF orientation and HEIC support through `pillow-heif`) with OpenCV as a fallback. The upload limit is 24 MB per image.

## Search vehicle history

Use **Vehicle history lookup** to search plates linked to saved events. OCR can show a plate read from an image, but it is not automatically attached to a violation because an image can contain multiple vehicles. Verify the plate and use **Add plate** on the correct event card. Confirm a violation before using **Record challan** to enter a challan reference and optional amount. The lookup shows confirmed violations, event counts, violation types, review state, and challans recorded in this app. Data is stored in `instance/traffic_history.db` and stays on this computer.

This feature does not connect to a government or police challan service. It cannot retrieve a vehicle owner's identity or challans that were issued elsewhere. Challan records are entered by the operator; violation counts are based on events confirmed in this app.

## Optional specialized models

The default COCO model does not include helmet or license-plate classes. Copy `.env.example` to `.env`, then set compatible Ultralytics YOLO weights in `.env`:

```powershell
$env:HELMET_MODEL = "C:\models\helmet.pt"
$env:PLATE_MODEL = "C:\models\plate.pt"
python app.py
```

The application reads `.env` at startup. `TRAFFIC_MODEL` defaults to `yolo11n.pt`; if no local copy exists, Ultralytics downloads it the first time you analyze an image.

The helmet model should include a class named `no helmet`, `no_helmet`, `nohelmet`, or `without helmet` for no-helmet events. A helmet model can include additional classes; those detections are drawn on the monitor. The plate model should detect plate boxes. The general model can also be changed with `TRAFFIC_MODEL` (for example, to a local `.pt` file). See `.env.example` for the settings.

## Detection behavior and limits

This is an operator-assistance prototype. Its detections are candidates, not citations or legal findings. Triple-riding classification depends on person boxes overlapping a motorcycle box. Signal crossing uses a simple red/green color estimate from detected traffic-light boxes and a center-point crossing of the configured line; camera placement, occlusion, night lighting, and traffic-light shape can affect it. Use a fixed camera that can see the signal and stop line, then tune the line in Quick settings.

No-helmet classification is disabled until a compatible helmet model is configured. Plate OCR is best effort and can return no result or an incorrect string; verify every plate before taking action. Models and EasyOCR run locally; performance depends on the computer's CPU/GPU.

## Project layout

```text
app.py                 Flask API and detection pipeline
templates/index.html   Dashboard
static/app.js           Camera, event review, and dashboard behavior
static/style.css        Dashboard styles
requirements.txt       Python dependencies
```
