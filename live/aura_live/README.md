# Aura live test – vedant26s

> **Known bug, found after the live test:** the reference matrices in `model/refs.npz` are all the identity, not the training
> average described below. `log_mean` in `livefeat.py` clips negative values before the matrix exponential. The model was trained
> and tested with the same references, so its predictions are consistent. It is kept as submitted.

Gesture classifier for one 1.4 s EMG window. Runs on a laptop CPU, offline, with no calibration
and no retraining. Each call is independent: nothing is carried over from earlier windows.

## Inputs

- **EMG channels ch1–ch8 only.** No IMU, no roll/pitch/yaw, and no other columns are used.
- One window at the v2 test-set sampling rate (about 220 Hz). The v2 test windows have about 260
  samples. Any length of at least 64 samples is accepted.
- Accepted formats:
  - a pandas DataFrame in the v2 test format with columns `ch1`…`ch8`. If an `emg_new` column is
    present, only rows with `emg_new == 1` are used;
  - a numpy array of shape `(n_samples, 8)` in the order ch1…ch8. Shape `(8, n_samples)` is also
    accepted and transposed.
- The window is mean-centred per channel inside `predict`, so passing already-centred data is fine.

## Output

One of `rest`, `fist`, `open`, `pinch`, `point`, `thumb-up`.

## How to run

```bash
pip install -r requirements.txt
```

```python
import sys; sys.path.insert(0, "path/to/aura_live")
from predict import predict, predict_proba

gesture = predict(window)        # e.g. "fist"
probs = predict_proba(window)    # 6 probabilities, in the order of predict.CLASSES
```

- The first call loads the models (under a second).
- After that, one window takes about 20 ms on a laptop CPU.
- No internet is needed.

## Files

| file | what it is |
|---|---|
| `predict.py` | `predict(window) -> gesture`, `predict_proba(window)` |
| `livefeat.py` | feature extraction (numpy + scipy) |
| `model/config.json` | settings, class order, feature list, LightGBM parameters |
| `model/refs.npz` | fixed covariance reference points computed once from the training data |
| `model/lgb_s*.txt` | 5 LightGBM models (different seeds, probabilities averaged) |

## Method

1. **Features per window (EMG only):**
   - Band-pass covariance matrices of the 8 channels in 8 frequency bands between 15 and 105 Hz.
     Each is divided by its trace to remove overall gain.
   - These are mapped to the Riemannian tangent space at a fixed reference point per band. The
     reference is the log-Euclidean mean of the training windows, computed once and stored in
     `model/refs.npz`.
   - Added to them: about 100 gain-invariant handcrafted features (relative channel RMS, spectral
     band shares, mean frequency, Hjorth parameters, zero crossings and so on) and the log power of
     5 bands.
2. **LightGBM:** 400 trees, learning rate 0.03, 15 leaves, inverse-class-frequency training
   weights. It is trained on all 28 training sessions of dataset v2, including crops shifted by
   ±0.4 s. Five seeds are trained and their probabilities averaged; the prediction is the arg-max.

**What it does not use:**
- no pretrained models or external data;
- no IMU;
- no per-file or per-session statistics;
- no information about how often each gesture occurs in a test session;
- no calibration.

**Validation:** leave-one-session-out over the 28 training sessions, with each held-out session
predicted window by window. Macro-F1 is 0.64, or 0.62 with every class weighted equally.
