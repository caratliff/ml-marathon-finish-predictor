import numpy as np

from marathon.model import FEATURES, evaluate, fit_final, load


def test_load_drops_leaky_and_bad_rows():
    d = load()
    assert "CATEGORY" not in d.columns
    assert d["sp4week"].max() < 25
    assert len(d) == 86


def test_models_beat_baselines():
    d = load()
    for setting in FEATURES:
        scores = {s.model: s.mae_min for s in evaluate(d, setting, repeats=3)}
        best_model = min(v for k, v in scores.items() if "baseline" not in k)
        best_baseline = min(v for k, v in scores.items() if "baseline" in k)
        assert best_model < best_baseline


def test_more_training_predicts_faster():
    m = fit_final(load(), "prerace", "Ridge regression")
    low, high = m.predict(np.array([[30, 12, 0], [110, 12, 0]]))
    assert high < low
