"""Per-window EMG features for the live test. Needs only numpy and scipy.

Input everywhere: one window as a float array of shape (n_samples, 8), EMG channels ch1..ch8,
sampled at ~220 Hz. Nothing here looks at any other window.
"""
import numpy as np
from scipy import signal

FS = 220.0
BANDS = [(15, 30), (30, 50), (50, 70), (70, 105), (20, 100)]

_bp = signal.butter(4, [20 / (FS / 2), 100 / (FS / 2)], btype="band", output="sos")
_notch = signal.iirnotch(50.0, 30.0, FS)
_env = signal.butter(2, 4 / (FS / 2), output="sos")
_band_sos = [signal.butter(4, [lo / (FS / 2), min(hi, 109) / (FS / 2)], btype="band", output="sos") for lo, hi in BANDS]
_IU = np.triu_indices(8)
_WT = np.where(_IU[0] == _IU[1], 1.0, np.sqrt(2))


def _prep(emg):
    x = np.asarray(emg, np.float64)
    x = x - x.mean(0, keepdims=True)
    y = signal.sosfiltfilt(_bp, x, axis=0)
    return x, signal.filtfilt(*_notch, y, axis=0)


def emg_features(emg):
    """Handcrafted EMG features of one window -> dict (EMG only, no IMU)."""
    f = {}
    emg, y = _prep(emg)
    d1 = np.diff(emg, axis=0)
    n = len(y)
    lr = np.log(np.sqrt((y ** 2).mean(0)) + 1e-6)
    f.update({f"lrms{i}": lr[i] for i in range(8)})
    f["lrms_mean"] = lr.mean()
    f.update({f"lrel{i}": lr[i] - lr.mean() for i in range(8)})
    mav = np.log(np.abs(y).mean(0) + 1e-6)
    wl = np.log(np.abs(np.diff(y, axis=0)).mean(0) + 1e-6)
    dr = np.log(np.sqrt((d1 ** 2).mean(0)) + 1e-6)
    lowr = np.log(np.sqrt((emg ** 2).mean(0)) + 1e-6)
    for i in range(8):
        f[f"lmav{i}"] = mav[i]
        f[f"wlr{i}"] = wl[i] - lr[i]
        f[f"ldiff{i}"] = dr[i]
        f[f"lraw{i}"] = lowr[i]
        f[f"lowratio{i}"] = lowr[i] - lr[i]
        f[f"drel{i}"] = dr[i] - dr.mean()
    dy = np.diff(y, axis=0); ddy = np.diff(dy, axis=0)
    mob = np.sqrt(dy.var(0) / (y.var(0) + 1e-12))
    comp = np.sqrt(ddy.var(0) / (dy.var(0) + 1e-12)) / (mob + 1e-12)
    zc = (np.diff(np.sign(y), axis=0) != 0).mean(0)
    for i in range(8):
        f[f"mob{i}"] = mob[i]; f[f"comp{i}"] = comp[i]; f[f"zc{i}"] = zc[i]
    fr, p = signal.welch(y, fs=FS, nperseg=min(128, n), axis=0)
    tot = p[(fr >= 20) & (fr <= 105)].sum(0) + 1e-12
    for lo, hi in [(20, 40), (40, 60), (60, 80), (80, 105)]:
        b = p[(fr >= lo) & (fr < hi)].sum(0)
        for i in range(8):
            f[f"bp{lo}_{i}"] = np.log(b[i] / tot[i] + 1e-9)
    mnf = (p * fr[:, None]).sum(0) / (p.sum(0) + 1e-12)
    f.update({f"mnf{i}": mnf[i] for i in range(8)})
    t3 = np.array_split(np.arange(n), 3)
    th = np.stack([np.log(np.sqrt((y[ix] ** 2).mean(0)) + 1e-6) for ix in t3])
    f.update({f"th_slope{i}": th[2, i] - th[0, i] for i in range(8)})
    f["th_slope_mean"] = (th[2] - th[0]).mean()
    env = np.sqrt(signal.sosfiltfilt(_env, y ** 2, axis=0).clip(1e-9))
    f["lrms_cv"] = np.std(np.log(env.mean(1) + 1e-6))
    c = np.corrcoef(y.T)
    for a, b in zip(*np.triu_indices(8, 1)):
        f[f"corr{a}{b}"] = c[a, b]
    sp = np.abs(np.fft.rfft(lr - lr.mean()))
    f.update({f"sdft{k}": sp[k] for k in range(1, 5)})
    return f


def _fn(C, fun):
    w, V = np.linalg.eigh(C)
    return (V * fun(np.clip(w, 1e-12, None))) @ V.T


BANDS8 = [(15, 25), (25, 35), (35, 45), (45, 55), (55, 70), (70, 85), (85, 105), (20, 100)]
_SOS = {}
# handcrafted features that are kept next to the tangent features ("sel")
SEL_PREFIX = ("lrel", "drel", "bp", "mnf", "wlr", "mob", "comp", "zc", "lowratio", "sdft", "th_slope")


def cov_bands(emg, bands=BANDS, with_logtrace=False):
    """(n_bands, 8, 8) band covariances, each divided by its trace (removes overall gain).
    with_logtrace=True also returns the log of each band's trace (overall band power)."""
    x = np.asarray(emg, np.float64); x = x - x.mean(0, keepdims=True)
    out, ltr = [], []
    for lo, hi in bands:
        if (lo, hi) not in _SOS:
            _SOS[(lo, hi)] = signal.butter(4, [lo / (FS / 2), min(hi, 109) / (FS / 2)], btype="band", output="sos")
        y = signal.sosfiltfilt(_SOS[(lo, hi)], x, axis=0)
        C = y.T @ y / len(y)
        tr = np.trace(C)
        out.append(C / tr + 1e-5 / 8 * np.eye(8))
        ltr.append(np.log(tr + 1e-12))
    return (np.stack(out), np.array(ltr)) if with_logtrace else np.stack(out)


def log_mean(Cs):
    """Log-Euclidean mean of a stack of SPD matrices (m, 8, 8)."""
    return _fn(np.mean([_fn(C, np.log) for C in Cs], 0), np.exp)


def _logm_stack(A):
    w, V = np.linalg.eigh(A)
    return (V * np.log(np.clip(w, 1e-12, None))[:, None, :]) @ np.swapaxes(V, 1, 2)


def tangent_global(Cs, refs):
    """Tangent vectors at fixed (training) reference points. Cs: (m, n_bands, d, d); refs: list of (d, d)."""
    Cs = np.asarray(Cs)
    if Cs.ndim == 3:
        Cs = Cs[None]
    d = Cs.shape[-1]
    iu = np.triu_indices(d); wt = np.where(iu[0] == iu[1], 1.0, np.sqrt(2))
    out = []
    for k, R in enumerate(refs):
        Ri = _fn(R, lambda w: w ** -0.5)
        out.append(_logm_stack(Ri @ Cs[:, k] @ Ri)[:, iu[0], iu[1]] * wt)
    return np.concatenate(out, 1)


def window_parts(emgs):
    """Everything the models need from a list of windows, before the training-fitted reference is applied:
    handcrafted feature dicts, 5-band and 8-band covariances, 5-band log traces."""
    feats, c5, c8, l5 = [], [], [], []
    for e in emgs:
        feats.append(emg_features(e))
        C, L = cov_bands(e, BANDS, with_logtrace=True)
        c5.append(C); l5.append(L); c8.append(cov_bands(e, BANDS8))
    return feats, np.stack(c5), np.stack(c8), np.stack(l5)


def model_inputs(parts, refs5, refs8, sel_cols):
    """Named input matrices (same names as in the CV kernel)."""
    feats, c5, c8, l5 = parts
    S = np.array([[f[c] for c in sel_cols] for f in feats])
    T5, T8 = tangent_global(c5, refs5), tangent_global(c8, refs8)
    return {"T5+sel+L": np.hstack([T5, S, l5]), "T8+sel+L": np.hstack([T8, S, l5])}


def log_mean_stack(Cs):
    """Log-Euclidean mean of (m, d, d), vectorised."""
    return _fn(_logm_stack(np.asarray(Cs)).mean(0), np.exp)
