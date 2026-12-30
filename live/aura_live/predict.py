"""Aura live test: predict(window) -> gesture.

One call = one 1.4 s window, 8 EMG channels (ch1..ch8), mean-centred, same sampling rate as the
v2 test set (~220 Hz). Uses EMG only (no IMU, no roll/pitch/yaw). Every call is independent:
nothing is remembered between windows, no internet, no retraining.

    from predict import predict
    predict(window)   # pandas DataFrame with columns ch1..ch8 (v2 test format), or numpy array (n_samples, 8)

Model: 5 LightGBM models (different seeds), probabilities averaged, arg-max. No pretrained models,
no class priors or other assumptions about how often each gesture occurs.
"""
import json, os
import numpy as np
import lightgbm as lgb

from livefeat import window_parts, model_inputs

CLASSES = ["rest", "fist", "open", "pinch", "point", "thumb-up"]
CH = [f"ch{i}" for i in range(1, 9)]
_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
_M = None


def _load():
    global _M
    if _M is None:
        cfg = json.load(open(os.path.join(_DIR, "config.json")))
        r = np.load(os.path.join(_DIR, "refs.npz"))
        refs5 = [r[f"r5_{k}"] for k in range(sum(k.startswith("r5_") for k in r.files))]
        refs8 = [r[f"r8_{k}"] for k in range(sum(k.startswith("r8_") for k in r.files))]
        boosters = [lgb.Booster(model_file=os.path.join(_DIR, f)) for f in cfg["lgb"]["files"]]
        _M = dict(cfg=cfg, refs5=refs5, refs8=refs8, boosters=boosters)
    return _M


def _to_array(window):
    if hasattr(window, "columns"):  # pandas DataFrame in the v2 test format
        df = window
        if "emg_new" in df.columns:
            df = df[df["emg_new"] == 1]
        x = df[CH].to_numpy(np.float64)
    else:
        x = np.asarray(window, np.float64)
        if x.ndim != 2:
            raise ValueError("window must be 2-D: (n_samples, 8)")
        if x.shape[1] != 8 and x.shape[0] == 8:
            x = x.T
        x = x[:, :8]
    if len(x) < 64:
        raise ValueError(f"window too short: {len(x)} samples")
    return x - x.mean(0, keepdims=True)


def predict_proba(window):
    """Class probabilities (order: CLASSES)."""
    M = _load(); cfg = M["cfg"]
    X = model_inputs(window_parts([_to_array(window)]), M["refs5"], M["refs8"], cfg["sel_cols"])
    x = np.nan_to_num(X[cfg["lgb"]["input"]]).astype(np.float32)
    return np.mean([b.predict(x) for b in M["boosters"]], 0)[0]


def predict(window):
    """One 1.4 s window -> one of: rest, fist, open, pinch, point, thumb-up."""
    return CLASSES[int(np.argmax(predict_proba(window)))]
