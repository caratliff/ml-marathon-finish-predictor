"""Data loading, baselines and models for marathon finish-time prediction.

Two prediction settings:

* ``prerace``: only what a runner knows before the race (last 4 weeks of
  training volume and pace, and whether they cross-train).
* ``inrace``: the same plus the half-marathon split, for a live estimate at
  the halfway mark.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "marathon.csv"

FEATURES = {
    "prerace": ["km4week", "sp4week", "xtrain"],
    "inrace": ["km4week", "sp4week", "xtrain", "wall21"],
}
TARGET = "time"  # finish time in hours


def load(path: Path = DATA) -> pd.DataFrame:
    """Load and clean the Kaggle marathon dataset (87 runners).

    The original ``CATEGORY`` column is a binned version of the finish time
    (A = under 3h, B = 3:00-3:22, ...), so it is dropped: using it as a
    feature leaks the answer into the model.
    """
    d = pd.read_csv(path)
    d = d.loc[:, ~d.columns.str.startswith("Unnamed")]
    d["wall21"] = pd.to_numeric(d["Wall21"], errors="coerce")
    # One row records a training speed of 11,125 km/h: a data-entry error.
    d = d[d["sp4week"].between(5, 25)].copy()
    return d[["km4week", "sp4week", "xtrain", "wall21", TARGET]].reset_index(drop=True)


class Riegel(BaseEstimator, RegressorMixin):
    """Riegel's formula, T2 = T1 * (D2 / D1) ** 1.06, from the half split."""

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return np.asarray(X)[:, -1] * 2 ** 1.06


class Mean(BaseEstimator, RegressorMixin):
    """Predict the average finish time: the floor any model must beat."""

    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


def candidates(setting: str) -> dict[str, BaseEstimator]:
    models = {
        "Average finish time (baseline)": Mean(),
        "Linear regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Ridge regression": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25))),
        # Monotonic constraints: more volume and faster training can only lower the
        # predicted time (and a faster half split can only lower it too).
        "Gradient boosting": HistGradientBoostingRegressor(
            max_iter=200, max_depth=2, learning_rate=0.05, min_samples_leaf=8,
            monotonic_cst=[-1, -1, 0] + ([1] if setting == "inrace" else []), random_state=0,
        ),
    }
    if setting == "inrace":
        models["Riegel formula (baseline)"] = Riegel()
    return models


@dataclass
class Score:
    model: str
    mae_min: float
    mae_sd: float
    r2: float


def evaluate(df: pd.DataFrame, setting: str, repeats: int = 20) -> list[Score]:
    """Repeated 5-fold cross-validation; errors reported in minutes."""
    d = df.dropna(subset=FEATURES[setting])
    X, y = d[FEATURES[setting]].to_numpy(), d[TARGET].to_numpy()
    out = []
    for name, model in candidates(setting).items():
        maes, r2s = [], []
        for r in range(repeats):
            pred = np.empty_like(y)
            for tr, te in KFold(5, shuffle=True, random_state=r).split(X):
                pred[te] = model.fit(X[tr], y[tr]).predict(X[te])
            maes.append(np.mean(np.abs(pred - y)) * 60)
            r2s.append(1 - np.sum((pred - y) ** 2) / np.sum((y - y.mean()) ** 2))
        out.append(Score(name, float(np.mean(maes)), float(np.std(maes)), float(np.mean(r2s))))
    return sorted(out, key=lambda s: s.mae_min)


def fit_final(df: pd.DataFrame, setting: str, name: str = "Ridge regression"):
    d = df.dropna(subset=FEATURES[setting])
    return candidates(setting)[name].fit(d[FEATURES[setting]].to_numpy(), d[TARGET].to_numpy())


def oof_predictions(df: pd.DataFrame, setting: str, name: str = "Ridge regression") -> pd.DataFrame:
    d = df.dropna(subset=FEATURES[setting]).copy()
    cv = KFold(5, shuffle=True, random_state=0)
    X, y = d[FEATURES[setting]].to_numpy(), d[TARGET].to_numpy()
    d["pred"] = cross_val_predict(candidates(setting)[name], X, y, cv=cv)
    return d


def hms(hours: float) -> str:
    s = int(round(hours * 3600))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"
