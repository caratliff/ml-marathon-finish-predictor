"""Flask app and JSON API for marathon finish-time predictions."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from marathon.model import hms  # noqa: E402

app = Flask(__name__)
MODELS = {name: joblib.load(ROOT / "models" / f"{name}.joblib") for name in ("prerace", "inrace")}
MARATHON_KM = 42.195
KM_PER_MI = 1.609344


def parse_time(text: str) -> float:
    """'1:31:18' (h:mm:ss), '5:30' (mm:ss) or '41' (minutes) -> hours."""
    try:
        parts = [float(p) for p in str(text).strip().split(":")]
    except ValueError:
        raise ValueError(f"can't read the time '{text}'") from None
    if not 1 <= len(parts) <= 3 or any(p < 0 for p in parts):
        raise ValueError(f"can't read the time '{text}'")
    seconds = sum(p * 60 ** (len(parts) - 1 - i) for i, p in enumerate(parts)) * (60 if len(parts) == 1 else 1)
    return seconds / 3600


def predict(payload: dict) -> dict:
    """Turn user inputs into up to three finish-time estimates."""
    unit = payload.get("unit", "km")
    to_km = KM_PER_MI if unit == "mi" else 1.0
    distance_km = float(payload["distance_4wk"]) * to_km
    pace_hours_per_km = parse_time(payload["avg_pace"]) / to_km
    if distance_km <= 0 or pace_hours_per_km <= 0:
        raise ValueError("Distance and pace must be positive")
    speed_kmh = 1 / pace_hours_per_km
    xtrain = 1.0 if str(payload.get("xtrain", "")).lower() in ("1", "true", "on", "yes") else 0.0

    results, notes = [], []
    pre = MODELS["prerace"]
    x = {"km4week": distance_km, "sp4week": speed_kmh, "xtrain": xtrain}
    for f in ("km4week", "sp4week"):
        lo, hi = pre["ranges"][f]["min"], pre["ranges"][f]["max"]
        if not lo <= x[f] <= hi:
            notes.append(f"Your {'4-week distance' if f == 'km4week' else 'training pace'} is outside the range "
                         "of runners the model learned from, so treat the training-based estimate as rough.")
    hours = float(pre["model"].predict(np.array([[x[f] for f in pre["features"]]]))[0])
    results.append({"method": "From your training", "hours": hours, "finish": hms(hours),
                    "detail": f"{pre['name']} on 4-week volume and pace · typical error ±11 min"})

    if payload.get("half_split"):
        half = parse_time(payload["half_split"])
        inr = MODELS["inrace"]
        x["wall21"] = half
        hours = float(inr["model"].predict(np.array([[x[f] for f in inr["features"]]]))[0])
        results.append({"method": "From your halfway split", "hours": hours, "finish": hms(hours),
                        "detail": "Adds the half-marathon split · typical error ±5 min"})

    if payload.get("race_time") and payload.get("race_distance_km"):
        d = float(payload["race_distance_km"])
        t = parse_time(payload["race_time"])
        hours = t * (MARATHON_KM / d) ** 1.06
        results.append({"method": "From a recent race", "hours": hours, "finish": hms(hours),
                        "detail": f"Riegel's formula from your {d:g} km race · assumes marathon-specific training"})

    return {"estimates": results, "notes": sorted(set(notes))}


@app.route("/", methods=["GET", "POST"])
def index():
    result, error = None, None
    if request.method == "POST":
        try:
            result = predict(request.form.to_dict())
        except (KeyError, ValueError) as e:
            error = f"Check your inputs: {e}"
    return render_template("index.html", result=result, error=error, form=request.form)


@app.post("/api/predict")
def api_predict():
    try:
        return jsonify(predict(request.get_json(force=True)))
    except (KeyError, ValueError, TypeError) as e:
        return jsonify({"error": str(e)}), 400


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))
