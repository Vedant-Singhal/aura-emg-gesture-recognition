"""Aura calibration-free EMG: full pipeline (runs on Kaggle).

1. Cut train recordings into test-like windows: centre 1.4 s of each guided segment (short rests dropped),
   mean-centred per channel; extra +-0.4 s shifted crops for gestures as augmentation.
2. Per-window EMG/IMU features + per-session robust z-scores (unsupervised, uses the session's own windows).
3. LightGBM with training sessions weighted by similarity to the target session.
4. Per-session decoding with the protocol's class counts (Hungarian assignment).
Validation: leave-one-session-out on the 28 train sessions.
"""
import glob, json, os, re, subprocess, sys, time
from collections import defaultdict

t_start = time.time()
try:
    import python_calamine  # noqa
except ImportError:
    if "AURA_DATA" not in os.environ:  # on Kaggle only
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "python-calamine"], check=False)

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy import signal
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score, pairwise_distances

try:
    import python_calamine  # noqa
    ENGINE = "calamine"
except ImportError:
    ENGINE = "openpyxl"

# Local run: set AURA_DATA / AURA_OUT. AURA_SMOKE=1 also shrinks the models for a quick code check.
SMOKE = os.environ.get("AURA_SMOKE") == "1"
if "AURA_DATA" in os.environ:
    DATA, OUT = os.environ["AURA_DATA"], os.environ["AURA_OUT"]
else:
    hits = glob.glob("/kaggle/input/**/sample_submission.csv", recursive=True)
    if not hits:
        raise SystemExit("Competition data not found: attach it on Kaggle, or set AURA_DATA and AURA_OUT")
    DATA = os.path.dirname(hits[0])
    OUT = "/kaggle/working"
print("data", DATA, "engine", ENGINE, flush=True)

C8 = [f"ch{i}" for i in range(1, 9)]
IMU = ["ax", "ay", "az", "gx", "gy", "gz"]
CLASSES = ["rest", "fist", "open", "pinch", "point", "thumb-up"]
CIDX = {c: i for i, c in enumerate(CLASSES)}
FS, WIN = 220.0, 1.4
num = lambda p: int(re.findall(r"_(\d+)\.xlsx", p)[0])


def log(*a):
    print(f"[{time.time()-t_start:6.0f}s]", *a, flush=True)


# ----------------------------------------------------------------------------- features
_bp = signal.butter(4, [20 / (FS / 2), 100 / (FS / 2)], btype="band", output="sos")
_notch = signal.iirnotch(50.0, 30.0, FS)
_lp4 = signal.butter(2, 4 / (FS / 2), output="sos")


def window_features(emg, imu):
    f = {}
    emg = emg.astype(np.float64)
    emg = emg - emg.mean(0, keepdims=True)
    y = signal.sosfiltfilt(_bp, emg, axis=0)
    y = signal.filtfilt(*_notch, y, axis=0)
    d1 = np.diff(emg, axis=0)
    n = len(y)
    lr = np.log(np.sqrt((y ** 2).mean(0)) + 1e-6)
    mav = np.log(np.abs(y).mean(0) + 1e-6)
    wl = np.log(np.abs(np.diff(y, axis=0)).mean(0) + 1e-6)
    dr = np.log(np.sqrt((d1 ** 2).mean(0)) + 1e-6)
    lowr = np.log(np.sqrt((emg ** 2).mean(0)) + 1e-6)
    dy = np.diff(y, axis=0); ddy = np.diff(dy, axis=0)
    mob = np.sqrt(dy.var(0) / (y.var(0) + 1e-12))
    comp = np.sqrt(ddy.var(0) / (dy.var(0) + 1e-12)) / (mob + 1e-12)
    zc = (np.diff(np.sign(y), axis=0) != 0).mean(0)
    fr, p = signal.welch(y, fs=FS, nperseg=min(128, n), axis=0)
    tot = p[(fr >= 20) & (fr <= 105)].sum(0) + 1e-12
    mnf = (p * fr[:, None]).sum(0) / (p.sum(0) + 1e-12)
    th = np.stack([np.log(np.sqrt((y[ix] ** 2).mean(0)) + 1e-6) for ix in np.array_split(np.arange(n), 3)])
    for i in range(8):
        f[f"lrms{i}"] = lr[i]
        f[f"lrel{i}"] = lr[i] - lr.mean()
        f[f"lmav{i}"] = mav[i]
        f[f"wlr{i}"] = wl[i] - lr[i]
        f[f"ldiff{i}"] = dr[i]
        f[f"lraw{i}"] = lowr[i]
        f[f"lowratio{i}"] = lowr[i] - lr[i]
        f[f"mob{i}"] = mob[i]
        f[f"comp{i}"] = comp[i]
        f[f"zc{i}"] = zc[i]
        f[f"mnf{i}"] = mnf[i]
        f[f"th_slope{i}"] = th[2, i] - th[0, i]
    for lo, hi in [(20, 40), (40, 60), (60, 80), (80, 105)]:
        b = p[(fr >= lo) & (fr < hi)].sum(0)
        for i in range(8):
            f[f"bp{lo}_{i}"] = np.log(b[i] / tot[i] + 1e-9)
    f["lrms_mean"] = lr.mean()
    f["th_slope_mean"] = (th[2] - th[0]).mean()
    env = signal.sosfiltfilt(_lp4, y ** 2, axis=0).clip(1e-9)
    f["lrms_cv"] = np.std(np.log(np.sqrt(env).mean(1) + 1e-6))
    c = np.corrcoef(y.T)
    for a, b in zip(*np.triu_indices(8, 1)):
        f[f"corr{a}{b}"] = c[a, b]
    sp = np.abs(np.fft.rfft(lr - lr.mean()))
    for k in range(1, 5):
        f[f"sdft{k}"] = sp[k]
    imu = imu.astype(np.float64)
    imu = imu - imu.mean(0, keepdims=True)
    for j, nm in enumerate(IMU):
        f[f"{nm}_std"] = np.log(imu[:, j].std() + 1e-6)
        f[f"{nm}_rng"] = np.log(np.ptp(imu[:, j]) + 1e-6)
        h = np.array_split(imu[:, j], 2)
        f[f"{nm}_half"] = h[1].mean() - h[0].mean()
    f["acc_norm_std"] = np.log(np.linalg.norm(imu[:, :3], axis=1).std() + 1e-6)
    f["gyr_norm_mean"] = np.log(np.linalg.norm(imu[:, 3:], axis=1).mean() + 1e-6)
    return f


def load_train():
    wins, raw23 = [], None
    for p in sorted(glob.glob(f"{DATA}/train/*.xlsx"), key=num):
        k = num(p)
        d = pd.read_excel(p, engine=ENGINE)
        d = d[d.emg_new == 1].reset_index(drop=True)
        if k == 23:
            raw23 = d.copy()
        key = d.label_source.astype(str) + "|" + d.label.fillna("NA").astype(str)
        d["seg"] = (key != key.shift()).cumsum()
        for s, g in d[d.label_source == "guided"].groupby("seg"):
            lab = g.label.iloc[0]
            if lab not in CLASSES:
                continue
            t = g.t.values
            if t[-1] - t[0] < 1.2:
                continue
            mid = (t[0] + t[-1]) / 2
            for sh in (0.0, -0.6, -0.4, -0.2, 0.2, 0.4, 0.6):
                if sh != 0 and lab == "rest":
                    continue
                a, b = mid + sh - WIN / 2, mid + sh + WIN / 2
                if sh != 0 and (a < t[0] or b > t[-1]):
                    continue
                w = g[(t >= a) & (t <= b)]
                if len(w) < 100:
                    continue
                wins.append(dict(emg=w[C8].values, imu=w[IMU].values, label=lab, session=f"train_{k}",
                                 seg=int(s), shift=sh))
        log("train", k, len(wins))
    return wins, raw23


def load_test():
    wins = []
    for p in sorted(glob.glob(f"{DATA}/test/*.xlsx"), key=num):
        k = num(p)
        d = pd.read_excel(p, engine=ENGINE)
        for aid, g in d.groupby("action_id", sort=False):
            wins.append(dict(emg=g[C8].values, imu=g[IMU].values, action_id=aid, session=f"test_{k}"))
        log("test", k)
    return wins


def featurize(wins):
    X = pd.DataFrame([window_features(w["emg"], w["imu"]) for w in wins])
    meta = pd.DataFrame([{k: v for k, v in w.items() if k not in ("emg", "imu")} for w in wins])
    return X, meta


# ---- Riemannian tangent-space features, re-centred per session (unsupervised)
R_BANDS = [(15, 30), (30, 50), (50, 70), (70, 105), (20, 100)]
R_SOS = [signal.butter(4, [lo / (FS / 2), hi / (FS / 2)], btype="band", output="sos") for lo, hi in R_BANDS]
IU = np.triu_indices(8)
WT = np.where(IU[0] == IU[1], 1.0, np.sqrt(2))


def _fn(C, f):
    w, V = np.linalg.eigh(C)
    return (V * f(np.clip(w, 1e-12, None))) @ V.T


def window_covs(emg):
    e = emg.astype(np.float64); e = e - e.mean(0)
    out = []
    for sos in R_SOS:
        y_ = signal.sosfiltfilt(sos, e, axis=0)
        C = y_.T @ y_ / len(y_)
        out.append(C + 1e-6 * np.trace(C) / 8 * np.eye(8))
    return np.stack(out)


def tangent_features(wins, sessions, ref_mask):
    """Re-centre each session at the log-Euclidean mean of its reference windows; log-map."""
    Cs = np.stack([window_covs(w["emg"]) for w in wins])
    T = np.zeros((len(wins), len(R_BANDS) * len(IU[0])))
    for s in np.unique(sessions):
        ix = np.where(sessions == s)[0]
        rx = ix[ref_mask[ix]]
        cols = []
        for b in range(len(R_BANDS)):
            R = _fn(np.mean([_fn(C, np.log) for C in Cs[rx, b]], 0), np.exp)
            Ri = _fn(R, lambda w: w ** -0.5)
            cols.append(np.stack([_fn(Ri @ C @ Ri, np.log)[IU] * WT for C in Cs[ix, b]]))
        T[ix] = np.concatenate(cols, 1)
    return pd.DataFrame(T, columns=[f"tg{j}" for j in range(T.shape[1])])


def match_train23(test_wins, raw23):
    """Find test_3 actions that are byte-identical slices of train_23 (public finding).
    Returns {action_id: guided label at the window centre}."""
    trd = np.round(np.diff(raw23[C8].values.astype(float), axis=0), 1)
    idx = defaultdict(list)
    for i in range(len(trd) - 3):
        idx[trd[i:i + 3].tobytes()].append(i)
    out = {}
    for w in test_wins:
        if w["session"] != "test_3":
            continue
        d = np.round(np.diff(w["emg"].astype(float), axis=0), 1)
        for j in range(0, min(40, len(d) - 3)):
            c = idx.get(d[j:j + 3].tobytes())
            if c:
                st = c[0] - j
                mid = raw23.iloc[min(st + len(w["emg"]) // 2, len(raw23) - 1)]
                out[w["action_id"]] = mid.label if mid.label_source == "guided" else None
                break
    return out


# ----------------------------------------------------------------------------- modelling helpers
def session_norm(df, feats, ref_mask):
    out = df[feats].copy()
    for s, idx in df.groupby("session").groups.items():
        ref = df.loc[idx][ref_mask.loc[idx]][feats]
        out.loc[idx] = (df.loc[idx, feats] - ref.median()) / (ref.std() + 1e-6)
    out.columns = [f"z_{c}" for c in feats]
    return out


def quotas(session, n):
    if session == "test_3b":  # truncated session: 4 full blocks + first thumb-up repetition
        q = {"fist": 6, "open": 6, "pinch": 6, "point": 6, "thumb-up": 1}
    else:
        q = {c: 6 for c in CLASSES[1:]}
    q["rest"] = n - sum(q.values())
    return q


def assign_cost(C, q):
    cols = np.array(sum([[ci] * q[c] for ci, c in enumerate(CLASSES)], []))
    r, ci = linear_sum_assignment(C[:, cols])
    out = np.empty(len(C), int)
    out[r] = cols[ci]
    return out


def refine(logP, E, q, beta=1.0, iters=10):
    n = len(logP)
    lab = assign_cost(-logP, q)
    for _ in range(iters):
        D = np.zeros((n, 6))
        for c in range(6):
            m = lab == c
            k = m.sum()
            if k == 0:
                continue
            s = E[m].sum(0)
            mu = np.repeat((s / k)[None], n, 0)
            if k > 1:
                mu[m] = (s[None] - E[m]) / (k - 1)
            D[:, c] = ((E - mu) ** 2).sum(1)
        D = D / (np.median(D) + 1e-9)
        new = assign_cost(-logP + beta * D, q)
        if (new == lab).all():
            break
        lab = new
    return lab


PARAMS = dict(objective="multiclass", num_class=6, n_estimators=500, learning_rate=0.03, num_leaves=15,
              min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
              reg_lambda=1.0, verbose=-1, n_jobs=-1)


def fit_predict(Xa, ya, wa, Xb, seeds=(0,)):
    P = np.zeros((len(Xb), 6))
    for sd in seeds:
        m = lgb.LGBMClassifier(**PARAMS, random_state=sd).fit(Xa, ya, sample_weight=wa)
        P += m.predict_proba(Xb) / len(seeds)
    return P


def decode(P, Zsub, sessions, method, beta=1.0):
    pred = np.empty(len(P), int)
    logP = np.log(P + 1e-6)
    for s in np.unique(sessions):
        idx = np.where(sessions == s)[0]
        q = quotas(s, len(idx))
        if method == "argmax":
            pred[idx] = P[idx].argmax(1)
        elif method == "hung":
            pred[idx] = assign_cost(-logP[idx], q)
        else:
            E = Zsub[idx]
            E = (E - E.mean(0)) / (E.std(0) + 1e-6)
            pred[idx] = refine(logP[idx], E, q, beta=beta)
    return pred


# ----------------------------------------------------------------------------- main
if __name__ == "__main__":
    tr_w, raw23 = load_train()
    te_w = load_test()
    lookup = match_train23(te_w, raw23)
    log("train_23 matches in test_3:", len(lookup), pd.Series(lookup).value_counts().to_dict())
    for w in te_w:
        if w["session"] == "test_3":
            w["session"] = "test_3a" if w["action_id"] in lookup else "test_3b"
    Xtr, mtr = featurize(tr_w)
    Xte, mte = featurize(te_w)
    feats = list(Xtr.columns)
    Ttr = tangent_features(tr_w, mtr.session.values, (mtr["shift"] == 0).values)
    Tte = tangent_features(te_w, mte.session.values, np.ones(len(te_w), bool))
    tg_cols = list(Ttr.columns)
    log("tangent features", Ttr.shape)
    tr = pd.concat([Xtr, mtr], axis=1)
    te = pd.concat([Xte, mte], axis=1)
    log("features", tr.shape, te.shape, te.session.value_counts().to_dict())

    ref_tr = tr["shift"] == 0
    Ztr = session_norm(tr, feats, ref_tr)
    Zte = session_norm(te, feats, pd.Series(True, index=te.index))
    Xa_all = pd.concat([tr[feats], Ztr, Ttr], axis=1)
    Xte_all = pd.concat([te[feats], Zte, Tte], axis=1)
    # twin model embedding: core z-features + tangent features
    Ztr = pd.concat([Ztr, Ttr], axis=1)
    Zte = pd.concat([Zte, Tte], axis=1)
    y = tr.label.map(CIDX).values
    sess = tr.session.values

    # session similarity (signature = median level/shape features over centre windows)
    sc = [f"lraw{i}" for i in range(8)] + [f"lrms{i}" for i in range(8)] + \
         [x for x in feats if x.startswith("corr")] + [f"mnf{i}" for i in range(8)]
    sig = pd.concat([tr[ref_tr].groupby("session")[sc].median(), te.groupby("session")[sc].median()])
    S = (sig - sig.mean()) / sig.std()
    D = pd.DataFrame(pairwise_distances(S), index=S.index, columns=S.index)
    for s in sorted(te.session.unique()):
        log("nearest train sessions to", s, D.loc[s, [i for i in D.index if i.startswith("train")]].nsmallest(3).round(2).to_dict())

    def wts(target, sessions, tau):
        if tau is None:
            return np.ones(len(sessions))
        return np.exp(-D.loc[target].reindex(sessions).values / tau) + 0.05

    emb_cols = [f"z_lrms{i}" for i in range(8)] + [f"z_lrel{i}" for i in range(8)] + [c for c in Ztr.columns if c.startswith("z_corr")] + tg_cols

    # ---- twin-session model: shrinkage LDA trained only on the K most similar train sessions
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    m0 = ref_tr.values
    train_sessions = [i for i in D.index if i.startswith("train")]

    def twin_lda(target, Zt, K=2, exclude=None):
        cand = [x for x in train_sessions if x != exclude]
        nb = D.loc[target, cand].nsmallest(K).index
        a = np.where(m0 & np.isin(sess, nb))[0]
        m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Ztr[emb_cols].values[a].clip(-6, 6), y[a])
        return m.predict_proba(Zt.clip(-6, 6))

    # ---- leave-one-session-out CV
    import xgboost as xgb

    def fit_predict_xgb(Xa, ya, wa, Xb, seeds=(0,)):
        P = np.zeros((len(Xb), 6))
        for sd in seeds:
            m = xgb.XGBClassifier(n_estimators=400, learning_rate=0.04, max_depth=4, subsample=0.8,
                                  colsample_bytree=0.4, min_child_weight=3, reg_lambda=2.0, tree_method="hist",
                                  n_jobs=-1, random_state=sd).fit(Xa, ya, sample_weight=wa)
            P += m.predict_proba(Xb) / len(seeds)
        return P

    PARAMS2 = dict(PARAMS, n_estimators=700, learning_rate=0.03, num_leaves=31, min_child_samples=30,
                   colsample_bytree=0.3, extra_trees=True, reg_lambda=3.0)

    def fit_predict_lgb2(Xa, ya, wa, Xb, seeds=(0,)):
        P = np.zeros((len(Xb), 6))
        for sd in seeds:
            m = lgb.LGBMClassifier(**PARAMS2, random_state=sd).fit(Xa, ya, sample_weight=wa)
            P += m.predict_proba(Xb) / len(seeds)
        return P

    # v7: LightGBM hyper-parameter sweep (each config also has its own similarity temperature)
    SWEEP = {
        "A_l7":   (dict(PARAMS, num_leaves=7, n_estimators=900, learning_rate=0.03, colsample_bytree=0.3, min_child_samples=25), 3.0),
        "B_l15s": (dict(PARAMS, n_estimators=800, learning_rate=0.025, colsample_bytree=0.3, subsample=0.7, reg_lambda=3.0), 3.0),
        "C_tau2": (dict(PARAMS), 2.0),
        "D_l31":  (dict(PARAMS, num_leaves=31, n_estimators=500, colsample_bytree=0.5, min_child_samples=40, reg_lambda=5.0), 3.0),
    }

    def fit_predict_cfg(prm, Xa, ya, wa, Xb, seeds=(0,)):
        P = np.zeros((len(Xb), 6))
        for sd in seeds:
            P += lgb.LGBMClassifier(**prm, random_state=sd).fit(Xa, ya, sample_weight=wa).predict_proba(Xb) / len(seeds)
        return P

    TAUS = [3.0]
    oof = {t: np.zeros((len(tr), 6)) for t in TAUS}
    oof_sw = {k: np.zeros((len(tr), 6)) for k in SWEEP}
    oof_tw = np.zeros((len(tr), 6))
    for s in np.unique(sess):
        b = np.where((sess == s) & m0)[0]
        a = np.where(sess != s)[0]
        for tau in TAUS:
            oof[tau][b] = fit_predict(Xa_all.iloc[a], y[a], wts(s, sess[a], tau), Xa_all.iloc[b])
        for k, (prm, tk) in SWEEP.items():
            oof_sw[k][b] = fit_predict_cfg(prm, Xa_all.iloc[a], y[a], wts(s, sess[a], tk), Xa_all.iloc[b])
        oof_tw[b] = twin_lda(s, Ztr[emb_cols].values[b], exclude=s)
        log("loso", s)
    yy, ss, E0 = y[m0], sess[m0], Ztr[emb_cols].values[m0]
    np.save(f"{OUT}/oof.npy", np.stack([oof[t][m0] for t in TAUS] + [oof_tw[m0]] + [oof_sw[k][m0] for k in SWEEP]))
    json.dump(list(SWEEP), open(f"{OUT}/sweep_names.json", "w"))
    tr[m0][["session", "seg", "label"]].to_csv(f"{OUT}/oof_keys.csv", index=False)
    for k in SWEEP:
        pr_ = decode(oof_sw[k][m0], E0, ss, "hung")
        log("sweep", k, "alone", round(f1_score(yy, pr_, average="macro"), 4))

    def blend(Pl, Pt, a):
        P = np.exp(a * np.log(Pl + 1e-6) + (1 - a) * np.log(Pt + 1e-6))
        return P / P.sum(1, keepdims=True)

    report = {}
    for tau in TAUS:
        for a in [1.0, 0.7, 0.5]:
            Pb = blend(oof[tau][m0], oof_tw[m0], a)
            for meth, beta in [("hung", 0), ("refine", 0.5), ("refine", 1.0)]:
                pr = decode(Pb, E0, ss, meth, beta)
                key = f"tau={tau}|a={a}|{meth}|beta={beta}"
                report[key] = f1_score(yy, pr, average="macro")
                log(key, round(report[key], 4))
    best = max(report, key=report.get)
    log("BEST", best, round(report[best], 4))
    tau_s, a_s, meth, beta_s = best.split("|")
    tau, a_bl, beta = float(tau_s.split("=")[1]), float(a_s.split("=")[1]), float(beta_s.split("=")[1])
    pb = decode(blend(oof[tau][m0], oof_tw[m0], a_bl), E0, ss, meth, beta)
    per = {s: round(f1_score(yy[ss == s], pb[ss == s], average="macro"), 3) for s in np.unique(ss)}
    log("per-session F1", per)

    # ---- final fit per test session (weights depend on target session)
    Pte = np.zeros((len(te), 6))
    comp = np.zeros((2 + len(SWEEP), len(te), 6))  # lgb, twin, sweep configs... (same order as oof.npy)
    Ete = Zte[emb_cols].values
    for s in sorted(te.session.unique()):
        b = np.where(te.session.values == s)[0]
        comp[0, b] = fit_predict(Xa_all, y, wts(s, sess, tau), Xte_all.iloc[b], seeds=(0, 1, 2))
        comp[1, b] = twin_lda(s, Ete[b])
        for j, (k, (prm, tk)) in enumerate(SWEEP.items()):
            comp[2 + j, b] = fit_predict_cfg(prm, Xa_all, y, wts(s, sess, tk), Xte_all.iloc[b], seeds=(0, 1))
        Pte[b] = blend(comp[0, b], comp[1, b], a_bl)
        log("final fit", s)
    np.save(f"{OUT}/test_components.npy", comp)
    pred = decode(Pte, Ete, te.session.values, meth, beta)
    te["gesture"] = [CLASSES[i] for i in pred]
    log("pred counts", pd.crosstab(te.session, te.gesture).to_dict())

    sub = pd.read_csv(f"{DATA}/sample_submission.csv")
    mp = dict(zip(te.action_id, te.gesture))
    # The train_23 copy inside test_3 is only used as a check here; its known labels are never submitted.
    lk = {k: v for k, v in lookup.items() if v in CLASSES}
    agree = np.mean([mp[k] == v for k, v in lk.items()])
    log(f"model agreement with train_23 truth on test_3a: {agree:.3f}")
    sub.assign(gesture=sub.action_id.map(mp)).to_csv(f"{OUT}/submission.csv", index=False)
    np.save(f"{OUT}/test_probs.npy", Pte)
    te[["action_id", "session", "gesture"]].to_csv(f"{OUT}/test_meta.csv", index=False)
    json.dump(dict(report=report, best=best, per_session=per, test3a_agree=agree), open(f"{OUT}/cv_report.json", "w"), indent=1)
    log("done")
