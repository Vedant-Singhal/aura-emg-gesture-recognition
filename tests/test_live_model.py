"""Checks of the packaged live model on synthetic noise (no competition data needed). Run: pytest"""
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "live", "aura_live"))
from predict import CLASSES, predict, predict_proba  # noqa: E402


def window(seed=0, n=300):
    return np.random.default_rng(seed).normal(scale=50, size=(n, 8))


def test_probabilities():
    p = predict_proba(window())
    assert p.shape == (6,) and np.isclose(p.sum(), 1)
    assert predict(window()) == CLASSES[int(p.argmax())]


def test_input_formats_agree():
    x = window()
    df = pd.DataFrame(x, columns=[f"ch{i}" for i in range(1, 9)])
    np.testing.assert_allclose(predict_proba(x), predict_proba(df))
    np.testing.assert_allclose(predict_proba(x), predict_proba(x.T))


def test_offset_and_history_do_not_matter():
    x = window()
    p = predict_proba(x)
    predict(window(1))
    np.testing.assert_allclose(p, predict_proba(x + 1000), rtol=1e-5)
