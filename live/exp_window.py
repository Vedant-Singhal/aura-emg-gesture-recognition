"""Live-test experiments: per-window models with NO session information.

The host's live test calls predict(window) on one 1.4 s, 8-channel EMG window (mean-centred).
So nothing that needs other windows of the same session is allowed here: no session z-scoring,
no per-session re-centring, no twin-session selection, no quota decoding.

Scores: LOSO macro-F1 with argmax, on centre windows. "bal" re-weights rest so every class has the
same total weight, because the live protocol is 6 gestures x 3 repetitions (balanced).

Usage: python live/exp_window.py
"""
import os, sys, time, warnings
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from features import train_windows, CLASSES
from livefeat import emg_features, cov_bands, BANDS, tangent_global, log_mean

CACHE = os.path.join(HERE, "cache_windows.npz")


def load():
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        return list(z["emg"]), z["y"], z["sess"], z["shift"]
    W = train_windows(shifts=(0.0, -0.4, 0.4))
    emg = np.empty(len(W), object); emg[:] = [w["emg"].astype(np.float32) for w in W]
    y = np.array([CLASSES.index(w["label"]) for w in W]); sess = np.array([w["session"] for w in W])
    sh = np.array([w["shift"] for w in W])
    np.savez(CACHE, emg=emg, y=y, sess=sess, shift=sh)
    return list(emg), y, sess, sh


def bal_weight(y):
    cnt = np.bincount(y, minlength=6).astype(float)
    return (cnt.max() / cnt)[y]


def score(y, pred):
    return f1_score(y, pred, average="macro"), f1_score(y, pred, average="macro", sample_weight=bal_weight(y))


PRM = dict(objective="multiclass", num_class=6, n_estimators=400, learning_rate=0.03, num_leaves=15,
           min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.4, reg_lambda=1.0,
           class_weight="balanced", verbose=-1, n_jobs=-1)


def loso_lgb(X, y, sess, c0, use_aug=True):
    P = np.zeros((len(y), 6))
    for s in np.unique(sess):
        a = (sess != s) & (c0 | use_aug); b = (sess == s) & c0
        m = lgb.LGBMClassifier(**PRM, random_state=0).fit(X[a], y[a])
        P[b] = m.predict_proba(X[b])
    return P


def loso_lr(X, y, sess, c0, C=0.05):
    P = np.zeros((len(y), 6))
    for s in np.unique(sess):
        a = (sess != s); b = (sess == s) & c0
        sc = StandardScaler().fit(X[a])
        m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(np.clip(sc.transform(X[a]), -6, 6), y[a])
        P[b] = m.predict_proba(np.clip(sc.transform(X[b]), -6, 6))
    return P


def loso_tangent(Cs, sess):
    """Global-reference tangent features; the reference is refit inside each fold on training windows only."""
    out = {}
    for s in np.unique(sess):
        a = sess != s
        refs = [log_mean(Cs[a, k]) for k in range(Cs.shape[1])]
        out[s] = refs
    return out


if __name__ == "__main__":
    t0 = time.time()
    emg, y, sess, sh = load()
    c0 = sh == 0
    print("windows", len(y), "centre", c0.sum(), f"{time.time()-t0:.0f}s", flush=True)
    F = pd.DataFrame([emg_features(e) for e in emg])
    Cs = np.stack([cov_bands(e) for e in emg])  # (n, nb, 8, 8), trace-normalised
    print("feats", F.shape, "covs", Cs.shape, f"{time.time()-t0:.0f}s", flush=True)
    inv = [c for c in F.columns if not c.startswith(("lrms", "lmav", "ldiff", "lraw"))] + ["lrms_mean"]
    res = {}

    def rep(name, P):
        m = c0
        res[name] = score(y[m], P[m].argmax(1))
        print(f"{name:28s} all {res[name][0]:.4f}  bal {res[name][1]:.4f}  ({time.time()-t0:.0f}s)", flush=True)
        return P

    PA = rep("lgb_all_emg", loso_lgb(F.values, y, sess, c0))
    PI = rep("lgb_invariant", loso_lgb(F[inv].values, y, sess, c0))
    # tangent features with a reference fitted on the training folds (leak-free)
    T = np.zeros((len(y), Cs.shape[1] * 36))
    PT_lr = np.zeros((len(y), 6)); PT_lgb = np.zeros((len(y), 6)); PIT = np.zeros((len(y), 6))
    for s in np.unique(sess):
        a, b = sess != s, (sess == s) & c0
        refs = [log_mean(Cs[a, k]) for k in range(Cs.shape[1])]
        Ta, Tb = tangent_global(Cs[a], refs), tangent_global(Cs[b], refs)
        sc = StandardScaler().fit(Ta)
        m = LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced").fit(np.clip(sc.transform(Ta), -6, 6), y[a])
        PT_lr[b] = m.predict_proba(np.clip(sc.transform(Tb), -6, 6))
        m = lgb.LGBMClassifier(**PRM, random_state=0).fit(Ta, y[a]); PT_lgb[b] = m.predict_proba(Tb)
        Xa = np.hstack([F[inv].values[a], Ta]); Xb = np.hstack([F[inv].values[b], Tb])
        m = lgb.LGBMClassifier(**PRM, random_state=0).fit(Xa, y[a]); PIT[b] = m.predict_proba(Xb)
    rep("lr_tangent_global", PT_lr)
    rep("lgb_tangent_global", PT_lgb)
    rep("lgb_invariant+tangent", PIT)
    rep("blend lgbI+T + lrT", 0.6 * PIT + 0.4 * PT_lr)
    rep("blend all4", (PA + PI + PIT + PT_lr) / 4)
    np.savez(os.path.join(HERE, "oof_exp_window.npz"), PA=PA, PI=PI, PIT=PIT, PT_lr=PT_lr, PT_lgb=PT_lgb, y=y, sess=sess, c0=c0)
