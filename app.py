"""Traffic violation detection review console.

The default YOLO model detects common COCO objects. Specialized helmet and
number-plate models can be plugged in through environment variables.
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import sqlite3
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file
from PIL import Image, ImageOps
from werkzeug.exceptions import RequestEntityTooLarge

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass
DB_PATH = ROOT / "instance" / "traffic_history.db"
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 24 * 1024 * 1024

VEHICLE_CLASSES = {"motorcycle", "bicycle", "car", "bus", "truck"}
PERSON_CLASS = "person"
TRAFFIC_LIGHT_CLASS = "traffic light"
PLATE_RE = re.compile(r"\b[A-Z]{2}[ -]?\d{1,2}[ -]?[A-Z]{1,3}[ -]?\d{3,4}\b")


def normalize_plate(value):
    return re.sub(r"[^A-Z0-9]", "", str(value or "").upper())


@contextmanager
def db_connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def init_db():
    with db_connect() as db:
        db.execute("CREATE TABLE IF NOT EXISTS vehicle_events (event_id TEXT PRIMARY KEY, plate_key TEXT NOT NULL DEFAULT '', payload TEXT NOT NULL)")
        db.execute("CREATE INDEX IF NOT EXISTS idx_vehicle_events_plate ON vehicle_events(plate_key)")
        db.execute("CREATE TABLE IF NOT EXISTS app_settings (setting_key TEXT PRIMARY KEY, setting_value TEXT NOT NULL)")


def get_setting(key, default):
    with db_connect() as db:
        row = db.execute("SELECT setting_value FROM app_settings WHERE setting_key=?", (key,)).fetchone()
    if row is None:
        return default
    try:
        return float(row["setting_value"])
    except (TypeError, ValueError):
        return default


def save_setting(key, value):
    with db_connect() as db:
        db.execute("INSERT INTO app_settings(setting_key, setting_value) VALUES(?,?) ON CONFLICT(setting_key) DO UPDATE SET setting_value=excluded.setting_value",
                   (key, str(value)))


def persist_event(event):
    plate = event.get("plate", "")
    plate_key = "" if plate == "Pending review" else normalize_plate(plate)
    with db_connect() as db:
        db.execute("INSERT INTO vehicle_events(event_id, plate_key, payload) VALUES(?,?,?) ON CONFLICT(event_id) DO UPDATE SET plate_key=excluded.plate_key, payload=excluded.payload",
                   (event["id"], plate_key, json.dumps(event)))


def load_saved_events(limit=500):
    with db_connect() as db:
        rows = db.execute("SELECT payload FROM vehicle_events ORDER BY rowid DESC LIMIT ?", (limit,)).fetchall()
    return [json.loads(row["payload"]) for row in rows]


def vehicle_history(plate):
    plate_key = normalize_plate(plate)
    with db_connect() as db:
        rows = db.execute("SELECT payload FROM vehicle_events WHERE plate_key=? ORDER BY rowid DESC", (plate_key,)).fetchall()
    records = [json.loads(row["payload"]) for row in rows]
    if not records:
        return None
    confirmed = [e for e in records if e.get("status") == "Confirmed"]
    challans = [e for e in records if e.get("challan")]
    counts = {}
    for event in records:
        if event.get("status") == "Confirmed":
            counts[event.get("type", "Other")] = counts.get(event.get("type", "Other"), 0) + 1
    return {"plate": plate_key, "total_records": len(records), "confirmed_violations": len(confirmed),
            "review_required": sum(e.get("status") == "Review required" for e in records),
            "dismissed": sum(e.get("status") == "Dismissed" for e in records),
            "challans": len(challans), "violation_breakdown": counts, "records": records}


def decode_uploaded_image(raw):
    """Decode common browser uploads with Pillow first, then OpenCV as a fallback."""
    try:
        with Image.open(io.BytesIO(raw)) as image:
            image.seek(0)  # Animated formats: analyze the first frame.
            image = ImageOps.exif_transpose(image).convert("RGB")
            rgb = np.asarray(image)
            if rgb.size == 0:
                return None
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        encoded = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None


init_db()


@app.errorhandler(RequestEntityTooLarge)
def request_too_large(_error):
    return jsonify({"error": "Image is too large. Choose a file smaller than 24 MB."}), 413


class DetectionEngine:
    def __init__(self):
        self.model = None
        self.helmet_model = None
        self.plate_model = None
        self.reader = None
        self.model_error = ""
        self.load_lock = threading.Lock()
        self.event_lock = threading.Lock()
        self.events = deque(maxlen=500)
        self.tracks = {}
        self.event_cooldowns = {}
        self.line_y = get_setting("line_y", 0.72)
        self.last_frame_at = 0.0
        self.frame_count = 0
        self.events.extend(load_saved_events())

    def _load_models(self):
        with self.load_lock:
            if self.model is not None:
                return
            try:
                from ultralytics import YOLO
                self.model = YOLO(os.getenv("TRAFFIC_MODEL", "yolo11n.pt"))
                helmet_path = os.getenv("HELMET_MODEL", "")
                plate_path = os.getenv("PLATE_MODEL", "")
                if helmet_path and Path(helmet_path).exists():
                    self.helmet_model = YOLO(helmet_path)
                if plate_path and Path(plate_path).exists():
                    self.plate_model = YOLO(plate_path)
            except Exception as exc:
                self.model_error = str(exc)
                raise RuntimeError(f"Could not load YOLO model: {exc}") from exc

    def status(self):
        return {
            "ready": self.model is not None,
            "loading": False,
            "error": self.model_error,
            "model": os.getenv("TRAFFIC_MODEL", "yolo11n.pt"),
            "helmet_model": bool(self.helmet_model),
            "plate_model": bool(self.plate_model),
            "ocr": self.reader is not None and self.reader is not False,
            "events": len(self.events),
            "frames": self.frame_count,
            "line_y": self.line_y,
        }

    def _ocr(self):
        if self.reader is False:
            return None
        if self.reader is None:
            try:
                import easyocr
                self.reader = easyocr.Reader(["en"], gpu=False, verbose=False)
            except Exception:
                self.reader = False
        return self.reader if self.reader is not False else None

    @staticmethod
    def _name(names, cls_id):
        return str(names.get(int(cls_id), cls_id)).lower().strip()

    def _predict(self, frame):
        self._load_models()
        result = self.model.predict(frame, verbose=False, conf=0.28)[0]
        names = result.names
        dets = []
        if result.boxes is not None:
            for box in result.boxes:
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                cls_id = int(box.cls[0].item())
                dets.append({"box": [x1, y1, x2, y2], "label": self._name(names, cls_id),
                             "confidence": float(box.conf[0].item()), "source": "general"})
        if self.helmet_model:
            result = self.helmet_model.predict(frame, verbose=False, conf=0.3)[0]
            if result.boxes is not None:
                for box in result.boxes:
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    cls_id = int(box.cls[0].item())
                    dets.append({"box": [x1, y1, x2, y2], "label": self._name(result.names, cls_id),
                                 "confidence": float(box.conf[0].item()), "source": "helmet"})
        return dets

    @staticmethod
    def _center(box):
        x1, y1, x2, y2 = box
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    @staticmethod
    def _inside(point, box, pad=0):
        x, y = point
        x1, y1, x2, y2 = box
        return x1 - pad <= x <= x2 + pad and y1 - pad <= y <= y2 + pad

    @staticmethod
    def _signal_state(frame, box):
        x1, y1, x2, y2 = box
        h, w = frame.shape[:2]
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return "unknown"
        hsv = cv2.cvtColor(cv2.resize(crop, (48, 96)), cv2.COLOR_BGR2HSV)
        red1 = cv2.inRange(hsv, (0, 95, 90), (12, 255, 255))
        red2 = cv2.inRange(hsv, (168, 95, 90), (180, 255, 255))
        green = cv2.inRange(hsv, (36, 70, 80), (92, 255, 255))
        red_ratio = cv2.countNonZero(red1 | red2) / (hsv.shape[0] * hsv.shape[1])
        green_ratio = cv2.countNonZero(green) / (hsv.shape[0] * hsv.shape[1])
        if red_ratio > 0.035 and red_ratio > green_ratio * 1.2:
            return "red"
        if green_ratio > 0.035 and green_ratio > red_ratio * 1.2:
            return "green"
        return "unknown"

    def _plate_text(self, frame, dets):
        candidates = []
        plate_labels = {"license plate", "licence plate", "number plate", "plate"}
        if self.plate_model:
            result = self.plate_model.predict(frame, verbose=False, conf=0.25)[0]
            if result.boxes is not None:
                for box in result.boxes:
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    candidates.append(frame[max(0,y1):y2, max(0,x1):x2])
        candidates.extend(frame[y1:y2, x1:x2] for x1,y1,x2,y2 in [d["box"] for d in dets if d["label"] in plate_labels])
        reader = self._ocr()
        if reader:
            if not candidates:
                # OCR on the whole image keeps the default flow useful; a plate detector improves precision.
                candidates = [frame]
            for crop in candidates[:6]:
                if crop.size == 0:
                    continue
                try:
                    for _, text, confidence in reader.readtext(crop):
                        normalized = re.sub(r"[^A-Z0-9 -]", "", text.upper()).strip()
                        match = PLATE_RE.search(normalized)
                        if match and confidence >= 0.3:
                            return re.sub(r"[ -]", "", match.group()), float(confidence)
                except Exception:
                    continue
        return "", 0.0

    def _add_event(self, kind, confidence, detail, frame, box=None):
        if box:
            cx, cy = self._center(box)
            h, w = frame.shape[:2]
            cooldown_key = (kind, round(cx / max(1, w) * 6), round(cy / max(1, h) * 6))
            now = time.time()
            if now - self.event_cooldowns.get(cooldown_key, 0) < 12:
                return None
            self.event_cooldowns[cooldown_key] = now
        event = {
            "id": f"evt-{uuid.uuid4().hex}",
            "time": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "type": kind,
            "confidence": round(max(0, min(1, float(confidence))), 2),
            "detail": detail,
            # Whole-frame OCR cannot reliably map a plate to a specific violation.
            # Let the operator link the recognized text to the correct event.
            "plate": "Pending review",
            "status": "Review required",
            "challan": None,
            "box": box,
            "thumbnail": "",
        }
        if box:
            x1,y1,x2,y2 = box
            crop = frame[max(0,y1):max(y1+1,y2), max(0,x1):max(x1+1,x2)]
            if crop.size:
                ok, buf = cv2.imencode(".jpg", crop)
                if ok:
                    event["thumbnail"] = "data:image/jpeg;base64," + __import__("base64").b64encode(buf).decode("ascii")
        with self.event_lock:
            self.events.appendleft(event)
            persist_event(event)
        return event

    def analyze(self, frame, live=False):
        h, w = frame.shape[:2]
        dets = self._predict(frame)
        vehicles = [d for d in dets if d["label"] in VEHICLE_CLASSES]
        people = [d for d in dets if d["label"] == PERSON_CLASS]
        lights = [d for d in dets if d["label"] == TRAFFIC_LIGHT_CLASS]
        signal = "unknown"
        if lights:
            signal = max((self._signal_state(frame, d["box"]) for d in lights), key=lambda s: {"red": 2, "green": 1, "unknown": 0}[s])

        plate, plate_conf = self._plate_text(frame, dets)
        emitted = []
        # A dedicated helmet model is required for a helmet finding. COCO alone has no helmet class.
        helmet_bad = [d for d in dets if d["source"] == "helmet" and any(t in d["label"] for t in ("no helmet", "without helmet", "no_helmet", "nohelmet"))]
        for d in helmet_bad:
            event = self._add_event("No helmet", d["confidence"], "Dedicated helmet model flagged a rider without a helmet.", frame, d["box"])
            if event:
                emitted.append(event)

        for vehicle in vehicles:
            vb = vehicle["box"]
            riders = [p for p in people if self._inside(self._center(p["box"]), vb, pad=8)]
            if vehicle["label"] == "motorcycle" and len(riders) >= 3:
                event = self._add_event("Triple riding", min(vehicle["confidence"], sum(p["confidence"] for p in riders[:3])/3),
                                        f"{len(riders)} person detections overlap one motorcycle; verify the frame.", frame, vb)
                if event:
                    emitted.append(event)
            # Crossing is keyed by nearest previous vehicle center; it is a review candidate, not legal evidence.
            cx, cy = self._center(vb)
            track_id = f"{vehicle['label']}:{round(cx / max(1,w) * 14)}"
            previous = self.tracks.get(track_id)
            line = h * self.line_y
            if live and signal == "red" and previous and previous[1] < line <= cy and abs(cy-previous[1]) > 4:
                event = self._add_event("Signal jumping", vehicle["confidence"], "Vehicle crossed the configured stop line while a detected signal appeared red.", frame, vb)
                if event:
                    emitted.append(event)
            if live:
                self.tracks[track_id] = (cx, cy)

        self.frame_count += 1
        self.last_frame_at = time.time()
        rendered = frame.copy()
        for d in dets:
            x1,y1,x2,y2 = d["box"]
            is_special = d["source"] == "helmet"
            color = (52, 206, 153) if not is_special else (49, 132, 255)
            cv2.rectangle(rendered, (x1,y1), (x2,y2), color, 2)
            cv2.putText(rendered, f"{d['label']} {d['confidence']:.0%}", (x1, max(18,y1-7)), cv2.FONT_HERSHEY_SIMPLEX, .48, color, 2)
        if live:
            y = int(h*self.line_y)
            cv2.line(rendered, (0,y), (w,y), (50, 175, 245), 2)
            cv2.putText(rendered, f"STOP LINE | SIGNAL {signal.upper()}", (12,max(22,y-10)), cv2.FONT_HERSHEY_SIMPLEX,.55,(50,175,245),2)
        ok, jpg = cv2.imencode(".jpg", rendered, [cv2.IMWRITE_JPEG_QUALITY, 82])
        result_events = [{k:v for k,v in e.items() if k != "thumbnail"} for e in emitted]
        return {"image": __import__("base64").b64encode(jpg).decode("ascii") if ok else "",
                "detections": [{"label":d["label"],"confidence":round(d["confidence"],2),"box":d["box"]} for d in dets],
                "vehicles": len(vehicles), "people": len(people), "signal": signal,
                "plate": plate, "plate_confidence": round(plate_conf,2), "events": result_events,
                "model": os.getenv("TRAFFIC_MODEL", "yolo11n.pt")}


engine = DetectionEngine()


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/api/status")
def api_status():
    return jsonify(engine.status())


@app.post("/api/analyze")
def api_analyze():
    if "frame" not in request.files:
        return jsonify({"error": "Choose an image or send a camera frame."}), 400
    raw = request.files["frame"].read()
    frame = decode_uploaded_image(raw)
    if frame is None:
        return jsonify({"error": "This image format could not be read. Try saving it as JPG or PNG and uploading again."}), 400
    try:
        result = engine.analyze(frame, live=request.form.get("live") == "true")
        return jsonify(result)
    except Exception as exc:
        engine.model_error = str(exc)
        return jsonify({"error": str(exc), "hint": "Install requirements and retry. The first run downloads the YOLO model."}), 503


@app.get("/api/events")
def api_events():
    with engine.event_lock:
        return jsonify(list(engine.events)[:120])


@app.get("/api/vehicles/<plate>")
def api_vehicle_history(plate):
    plate_key = normalize_plate(plate)
    if not 4 <= len(plate_key) <= 15:
        return jsonify({"error": "Enter a valid plate using 4 to 15 letters or digits."}), 400
    history = vehicle_history(plate_key)
    if not history:
        return jsonify({"error": f"No saved events found for {plate_key}."}), 404
    return jsonify(history)


@app.post("/api/events/<event_id>/plate")
def api_event_plate(event_id):
    plate = normalize_plate((request.get_json(silent=True) or {}).get("plate", ""))
    if not 4 <= len(plate) <= 15:
        return jsonify({"error": "Enter a plate using 4 to 15 letters or digits."}), 400
    with engine.event_lock:
        event = next((e for e in engine.events if e["id"] == event_id), None)
        if not event:
            return jsonify({"error": "Event not found."}), 404
        event["plate"] = plate
        persist_event(event)
        return jsonify(event)


@app.post("/api/events/<event_id>/challan")
def api_event_challan(event_id):
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Send challan details as JSON."}), 400
    challan_number = str(data.get("challan_number", "")).strip()[:80]
    amount_text = str(data.get("amount", "")).strip()
    try:
        amount = round(float(amount_text), 2) if amount_text else None
        if amount is not None and amount < 0:
            raise ValueError()
    except ValueError:
        return jsonify({"error": "Challan amount must be a non-negative number."}), 400
    with engine.event_lock:
        event = next((e for e in engine.events if e["id"] == event_id), None)
        if not event:
            return jsonify({"error": "Event not found."}), 404
        if event.get("status") != "Confirmed":
            return jsonify({"error": "Confirm the violation before recording a challan."}), 400
        if not event.get("plate") or event.get("plate") == "Pending review":
            return jsonify({"error": "Add the vehicle plate to this event first."}), 400
        event["challan"] = {"number": challan_number or "Not provided", "amount": amount,
                            "date": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")}
        persist_event(event)
        return jsonify(event)


@app.post("/api/events/<event_id>/status")
def api_event_status(event_id):
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or "status" not in data:
        return jsonify({"error": "Choose Confirmed, Dismissed, or Review required."}), 400
    status = data["status"]
    if status not in {"Review required", "Confirmed", "Dismissed"}:
        return jsonify({"error": "Invalid status."}), 400
    with engine.event_lock:
        event = next((e for e in engine.events if e["id"] == event_id), None)
        if not event:
            return jsonify({"error": "Event not found."}), 404
        event["status"] = status
        persist_event(event)
        return jsonify(event)


@app.post("/api/settings")
def api_settings():
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or "line_y" not in data:
            return jsonify({"error": "Send a stop line position as JSON."}), 400
        value = float(data["line_y"])
        if not 0.25 <= value <= 0.95:
            raise ValueError()
        engine.line_y = value
        save_setting("line_y", value)
        engine.tracks.clear()
        return jsonify({"line_y": value})
    except (ValueError, TypeError):
        return jsonify({"error": "Stop line must be between 25% and 95% of the frame height."}), 400


@app.get("/api/export.csv")
def export_csv():
    with engine.event_lock:
        rows = list(engine.events)
    output = io.StringIO()
    fields = ["id", "time", "type", "confidence", "plate", "status", "challan_number", "challan_amount", "detail"]
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        challan = row.get("challan") or {}
        output_row = {k: row.get(k, "") for k in fields}
        output_row["challan_number"] = challan.get("number", "")
        output_row["challan_amount"] = challan.get("amount", "")
        writer.writerow(output_row)
    return send_file(io.BytesIO(output.getvalue().encode("utf-8-sig")), mimetype="text/csv",
                     as_attachment=True, download_name="traffic-violation-events.csv")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", "5000")), debug=False, threaded=True)
