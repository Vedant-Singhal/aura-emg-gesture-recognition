"""Window extraction + feature engineering for the Aura EMG challenge.

Test windows = centre 1.4 s of each guided segment (verified via test_3/train_23 overlap),
mean-centred per channel. We reproduce that on train and add shifted crops for augmentation.
"""
import glob, os, re
import numpy as np
import pandas as pd
from scipy import signal

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "pq")
C8 = [f"ch{i}" for i in range(1, 9)]
IMU = ["ax", "ay", "az", "gx", "gy", "gz"]
CLASSES = ["rest", "fist", "open", "pinch", "point", "thumb-up"]
FS = 220.0
WIN = 1.4

_bp = signal.butter(4, [20 / (FS / 2), 100 / (FS / 2)], btype="band", output="sos")
_notch = signal.iirnotch(50.0, 30.0, FS)


def _prep_emg(x):
    x = x - x.mean(0, keepdims=True)
    y = signal.sosfiltfilt(_bp, x, axis=0)
    y = signal.filtfilt(*_notch, y, axis=0)
    return y


def window_features(emg, imu):
    """emg: (n,8) raw (mean-centred) ; imu: (n,6)."""
    f = {}
    emg = emg.astype(np.float64)
    emg = emg - emg.mean(0, keepdims=True)
    y = _prep_emg(emg)
    d1 = np.diff(emg, axis=0)  # raw first difference (high-pass), robust alternative
    n = len(y)
    rms = np.sqrt((y ** 2).mean(0)) + 1e-6
    lr = np.log(rms)
    for i in range(8):
        f[f"lrms{i}"] = lr[i]
    f["lrms_mean"] = lr.mean()
    for i in range(8):
        f[f"lrel{i}"] = lr[i] - lr.mean()  # spatial pattern, gain-invariant
    mav = np.log(np.abs(y).mean(0) + 1e-6)
    wl = np.log(np.abs(np.diff(y, axis=0)).mean(0) + 1e-6)
    dr = np.log(np.sqrt((d1 ** 2).mean(0)) + 1e-6)
    lowr = np.log(np.sqrt((emg ** 2).mean(0)) + 1e-6)  # incl. low-freq / motion content
    for i in range(8):
        f[f"lmav{i}"] = mav[i]
        f[f"wlr{i}"] = wl[i] - lr[i]  # ~ dominant frequency proxy
        f[f"ldiff{i}"] = dr[i]
        f[f"lraw{i}"] = lowr[i]
        f[f"lowratio{i}"] = lowr[i] - lr[i]
    # Hjorth
    dy = np.diff(y, axis=0)
    ddy = np.diff(dy, axis=0)
    mob = np.sqrt(dy.var(0) / (y.var(0) + 1e-12))
    comp = np.sqrt(ddy.var(0) / (dy.var(0) + 1e-12)) / (mob + 1e-12)
    zc = (np.diff(np.sign(y), axis=0) != 0).mean(0)
    for i in range(8):
        f[f"mob{i}"] = mob[i]
        f[f"comp{i}"] = comp[i]
        f[f"zc{i}"] = zc[i]
    # spectral bands
    fr, p = signal.welch(y, fs=FS, nperseg=min(128, n), axis=0)
    tot = p[(fr >= 20) & (fr <= 105)].sum(0) + 1e-12
    for lo, hi in [(20, 40), (40, 60), (60, 80), (80, 105)]:
        b = p[(fr >= lo) & (fr < hi)].sum(0)
        for i in range(8):
            f[f"bp{lo}_{i}"] = np.log(b[i] / tot[i] + 1e-9)
    mnf = (p * fr[:, None]).sum(0) / (p.sum(0) + 1e-12)
    for i in range(8):
        f[f"mnf{i}"] = mnf[i]
    # temporal thirds
    t3 = np.array_split(np.arange(n), 3)
    th = np.stack([np.log(np.sqrt((y[ix] ** 2).mean(0)) + 1e-6) for ix in t3])
    for i in range(8):
        f[f"th_slope{i}"] = th[2, i] - th[0, i]
    f["th_slope_mean"] = (th[2] - th[0]).mean()
    f["lrms_cv"] = np.std(np.log(np.sqrt(signal.sosfiltfilt(signal.butter(2, 4 / (FS / 2), output="sos"), y ** 2, axis=0).clip(1e-9)).mean(1) + 1e-6))
    # channel correlation (spatial covariance structure)
    c = np.corrcoef(y.T)
    iu = np.triu_indices(8, 1)
    for k, (a, b) in enumerate(zip(*iu)):
        f[f"corr{a}{b}"] = c[a, b]
    # spatial DFT magnitude of rel pattern (rotation invariant)
    sp = np.abs(np.fft.rfft(lr - lr.mean()))
    for k in range(1, 5):
        f[f"sdft{k}"] = sp[k]
    # IMU
    imu = imu.astype(np.float64)
    imu = imu - imu.mean(0, keepdims=True)
    for j, nm in enumerate(IMU):
        f[f"{nm}_std"] = np.log(imu[:, j].std() + 1e-6)
        f[f"{nm}_rng"] = np.log(np.ptp(imu[:, j]) + 1e-6)
        h = np.array_split(imu[:, j], 2)
        f[f"{nm}_half"] = h[1].mean() - h[0].mean()
    f["acc_norm_std"] = np.log(np.linalg.norm(imu[:, :3], axis=1).std() + 1e-6)
    f["gyr_norm_mean"] = np.log(np.linalg.norm(imu[:, 3:], axis=1).mean() + 1e-6)
    f["n_rows"] = n
    return f


def _num(p):
    return int(re.findall(r"_(\d+)\.parquet", p)[0])


def train_windows(shifts=(0.0,)):
    """Return list of dicts with emg, imu, label, session, seg, shift."""
    out = []
    for p in sorted(glob.glob(f"{ROOT}/train_*.parquet"), key=_num):
        k = _num(p)
        d = pd.read_parquet(p)
        d = d[d.emg_new == 1].reset_index(drop=True)
        key = d.label_source.astype(str) + "|" + d.label.fillna("NA").astype(str)
        d["seg"] = (key != key.shift()).cumsum()
        dg = d[d.label_source == "guided"]
        for s, g in dg.groupby("seg"):
            lab = g.label.iloc[0]
            if lab not in CLASSES:
                continue
            t = g.t.values
            dur = t[-1] - t[0]
            if dur < 1.2:  # short rests are not in test
                continue
            mid = (t[0] + t[-1]) / 2
            for sh in shifts:
                if sh != 0 and lab == "rest":
                    continue
                c = mid + sh
                a, b = c - WIN / 2, c + WIN / 2
                if a < t[0] - 1e-6 or b > t[-1] + 1e-6:
                    if sh != 0:
                        continue
                m = (t >= a) & (t <= b)
                w = g[m]
                if len(w) < 100:
                    continue
                out.append(dict(emg=w[C8].values, imu=w[IMU].values, label=lab, session=f"train_{k}",
                                seg=int(s), shift=sh, dur=dur))
    return out


def test_windows():
    out = []
    for p in sorted(glob.glob(f"{ROOT}/test_*.parquet"), key=_num):
        k = _num(p)
        d = pd.read_parquet(p)
        for aid, g in d.groupby("action_id", sort=False):
            out.append(dict(emg=g[C8].values, imu=g[IMU].values, action_id=aid, session=f"test_{k}"))
    return out


def featurize(wins):
    rows = [window_features(w["emg"], w["imu"]) for w in wins]
    X = pd.DataFrame(rows)
    meta = pd.DataFrame([{k: v for k, v in w.items() if k not in ("emg", "imu")} for w in wins])
    return X, meta


if __name__ == "__main__":
    import time
    t0 = time.time()
    tw = train_windows(shifts=(0.0, -0.4, 0.4))
    Xtr, mtr = featurize(tw)
    Xtr.join(mtr).to_parquet(f"{ROOT}/feat_train.parquet")
    print("train", Xtr.shape, mtr[mtr["shift"] == 0].groupby("session").label.value_counts().unstack().describe().round(1).to_string(), time.time() - t0)
    te = test_windows()
    Xte, mte = featurize(te)
    Xte.join(mte).to_parquet(f"{ROOT}/feat_test.parquet")
    print("test", Xte.shape, time.time() - t0)
