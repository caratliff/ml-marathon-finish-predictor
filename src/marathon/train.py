"""Evaluate every model, save the chosen ones, and draw the README figures.

Run from the repo root:  python -m marathon.train   (with PYTHONPATH=src)
"""
from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.model_selection import KFold, cross_val_predict  # noqa: E402

from marathon.model import DATA, FEATURES, ROOT, evaluate, fit_final, hms, load, oof_predictions  # noqa: E402

MODELS = ROOT / "models"
ASSETS = ROOT / "assets"
CHOSEN = {"prerace": "Gradient boosting", "inrace": "Ridge regression"}

plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "font.size": 10})
ORANGE, TEAL, GREY = "#fc4c02", "#00798c", "#8d96a3"


def leaky_mae() -> float:
    """MAE of the original model's setup, which used CATEGORY (a binned finish time)."""
    raw = pd.read_csv(DATA)
    raw = raw[raw["sp4week"].between(5, 25)]
    X = pd.get_dummies(raw[["km4week", "sp4week", "xtrain", "CATEGORY"]], columns=["CATEGORY"]).astype(float)
    pred = cross_val_predict(LinearRegression(), X, raw["time"], cv=KFold(5, shuffle=True, random_state=0))
    return float(np.mean(np.abs(pred - raw["time"])) * 60)


def main() -> None:
    MODELS.mkdir(exist_ok=True)
    ASSETS.mkdir(exist_ok=True)
    df = load()

    metrics: dict = {"n_runners": int(len(df)), "leaky_original_mae_min": round(leaky_mae(), 1), "settings": {}}
    for setting in FEATURES:
        scores = evaluate(df, setting)
        metrics["settings"][setting] = [s.__dict__ | {"mae_min": round(s.mae_min, 1), "mae_sd": round(s.mae_sd, 1),
                                                       "r2": round(s.r2, 2)} for s in scores]
        model = fit_final(df, setting, CHOSEN[setting])
        joblib.dump({"model": model, "features": FEATURES[setting], "name": CHOSEN[setting],
                     "ranges": df[FEATURES[setting]].agg(["min", "max"]).to_dict()},
                    MODELS / f"{setting}.joblib")
        print(f"\n{setting}")
        for s in scores:
            print(f"  {s.model:32} MAE {s.mae_min:5.1f} ± {s.mae_sd:.1f} min   R² {s.r2:.2f}")
    (MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Figure 1: cross-validated error by model and setting.
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharex=True)
    for ax, (setting, title) in zip(axes, [("prerace", "Before the race"), ("inrace", "At the halfway mark")]):
        rows = metrics["settings"][setting][::-1]
        names = [r["model"] for r in rows]
        vals = [r["mae_min"] for r in rows]
        cols = [GREY if "baseline" in n else (ORANGE if n == CHOSEN[setting] else TEAL) for n in names]
        ax.barh(names, vals, xerr=[r["mae_sd"] for r in rows], color=cols, capsize=3)
        for i, v in enumerate(vals):
            ax.text(v + 0.6, i, f"{v:.1f} min", va="center", fontsize=9)
        ax.set(title=title, xlabel="Average error (minutes, cross-validated)")
    plt.tight_layout()
    plt.savefig(ASSETS / "model_comparison.png", bbox_inches="tight")
    plt.close()

    # Figure 2: predicted vs actual, out-of-fold.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, setting, title in [(axes[0], "prerace", "Before the race"), (axes[1], "inrace", "At the halfway mark")]:
        o = oof_predictions(df, setting, CHOSEN[setting])
        ax.scatter(o["time"], o["pred"], s=22, alpha=.8, color=ORANGE if setting == "prerace" else TEAL)
        lim = [2.2, 4.3]
        ax.plot(lim, lim, ls="--", color=GREY, lw=1)
        ax.set(xlim=lim, ylim=lim, title=f"{title}: {CHOSEN[setting].lower()}", xlabel="Actual finish (hours)")
    axes[0].set_ylabel("Predicted finish (hours)")
    plt.tight_layout()
    plt.savefig(ASSETS / "predicted_vs_actual.png", bbox_inches="tight")
    plt.close()

    # Figure 3: what the pre-race model has learned about training volume.
    pre = joblib.load(MODELS / "prerace.joblib")["model"]
    km = np.linspace(15, 140, 60)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for sp, c in [(11, GREY), (12, TEAL), (13, ORANGE)]:
        pace = 60 / sp
        X = np.column_stack([km, np.full_like(km, sp), np.zeros_like(km)])
        ax.plot(km, pre.predict(X), color=c, lw=2, label=f"Training at {int(pace)}:{round(pace % 1 * 60):02d}/km")
    ax.set(title="Volume helps up to about 90 km per 4 weeks, then the data runs thin",
           xlabel="Km run in the last 4 weeks", ylabel="Predicted finish (hours)")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(ASSETS / "volume_effect.png", bbox_inches="tight")
    plt.close()

    # Case study: my own marathons from Strava.
    mine = pd.read_csv(ROOT / "data" / "my_marathons.csv")
    mine["predicted_hours"] = pre.predict(mine[FEATURES["prerace"]].to_numpy())
    mine["error_min"] = (mine["predicted_hours"] - mine["finish_hours"]) * 60
    mine.round(2).to_csv(ASSETS / "my_marathons_predictions.csv", index=False)
    print("\nMy marathons")
    for r in mine.itertuples():
        actual, predicted = hms(r.finish_hours), hms(r.predicted_hours)
        print(f"  {r.race:22} actual {actual}  predicted {predicted}  ({r.error_min:+.0f} min)")
    print(f"\nOriginal model with leaked CATEGORY column: {metrics['leaky_original_mae_min']} min (not a real result)")


if __name__ == "__main__":
    main()
