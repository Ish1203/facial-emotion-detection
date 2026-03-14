import sys
import os

# Allow imports from project root when running from app/ subfolder
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from flask import Flask, render_template, Response, jsonify
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import threading
import time

app = Flask(__name__)

# ── Load model & face detector ─────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "emotion_cnn_best.h5")
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

model        = load_model(MODEL_PATH)
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
COLORS   = {
    "Angry":    (0,   0,   220),
    "Disgust":  (0,   180, 100),
    "Fear":     (180, 0,   180),
    "Happy":    (0,   210, 210),
    "Neutral":  (180, 180, 180),
    "Sad":      (220, 120, 0),
    "Surprise": (0,   200, 255),
}

# ── Shared state ────────────────────────────────────────────────────────────
latest_prediction = {"emotion": "—", "confidence": 0.0, "all": {}}
lock = threading.Lock()

# ── Camera capture ──────────────────────────────────────────────────────────
camera = cv2.VideoCapture(0)


def preprocess_face(face_roi):
    gray     = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
    resized  = cv2.resize(gray, (48, 48))
    return (resized / 255.0).reshape(1, 48, 48, 1)


def draw_overlay(frame, x, y, w, h, emotion, confidence, color):
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    label = f"{emotion}  {confidence:.0%}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(frame, (x, y - th - 14), (x + tw + 12, y), color, -1)
    cv2.putText(frame, label, (x + 6, y - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    bar_w = int(w * confidence)
    cv2.rectangle(frame, (x, y + h + 4), (x + w,     y + h + 10), (60, 60, 60), -1)
    cv2.rectangle(frame, (x, y + h + 4), (x + bar_w, y + h + 10), color,        -1)


def generate_frames():
    global latest_prediction
    while True:
        success, frame = camera.read()
        if not success:
            break

        gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray_full, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48)
        )

        for (x, y, w, h) in faces:
            face_roi   = frame[y:y + h, x:x + w]
            inp        = preprocess_face(face_roi)
            preds      = model.predict(inp, verbose=0)[0]
            idx        = int(np.argmax(preds))
            emotion    = EMOTIONS[idx]
            confidence = float(preds[idx])
            color      = COLORS[emotion]

            draw_overlay(frame, x, y, w, h, emotion, confidence, color)

            with lock:
                latest_prediction = {
                    "emotion":    emotion,
                    "confidence": round(confidence, 4),
                    "all": {EMOTIONS[i]: round(float(preds[i]), 4)
                            for i in range(len(EMOTIONS))}
                }

        _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" +
               buffer.tobytes() + b"\r\n")

        time.sleep(0.01)


# ── Routes ───────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/predict")
def predict():
    with lock:
        return jsonify(latest_prediction)


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
