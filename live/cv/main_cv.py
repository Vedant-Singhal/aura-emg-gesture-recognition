
# ============================================================================ live-test CV (appended to livefeat.py)
# Per-window models only: nothing may use other windows of the held-out session.
import glob, json, os, subprocess, sys, time, warnings
warnings.filterwarnings("ignore")
SMOKE = os.environ.get("AURA_SMOKE") == "1"
if not SMOKE:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tabicl"], check=False)
import pandas as pd
import lightgbm as lgb
from scipy import signal as _sg
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

T0 = time.time()
def log(*a):
    print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)

if SMOKE:
    SRC, OUT = os.environ["AURA_DS"], os.environ["AURA_OUT"]
else:
    SRC, OUT = glob.glob("/kaggle/input/**/live_windows.npz", recursive=True)[0], "/kaggle/working"
z = np.load(SRC)
_E, _O = z["emg"], z["off"]
emg = [_E[a:b] for a, b in zip(_O[:-1], _O[1:])]
y, sess, sh = z["y"], z["sess"], z["shift"]
c0 = sh == 0
log("windows", len(y))

PRM = dict(objective="multiclass", num_class=6, n_estimators=400, learning_rate=0.03, num_leaves=15,
           min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.4, reg_lambda=1.0,
           class_weight="balanced", verbose=-1, n_jobs=-1)
if SMOKE:
    PRM["n_estimators"] = 20


def bal_weight(yy):
    cnt = np.bincount(yy, minlength=6).astype(float)
    return (cnt.max() / np.maximum(cnt, 1))[yy]


def score(P):
    m = c0 & (P.sum(1) > 0)
    pr = P[m].argmax(1)
    return round(f1_score(y[m], pr, average="macro"), 4), round(f1_score(y[m], pr, average="macro", sample_weight=bal_weight(y[m])), 4)


FIVE = [(15, 30), (30, 50), (50, 70), (70, 105), (20, 100)]
EIGHT = [(15, 25), (25, 35), (35, 45), (45, 55), (55, 70), (70, 85), (85, 105), (20, 100)]


def _sos(lo, hi):
    return _sg.butter(4, [lo / (FS / 2), min(hi, 109) / (FS / 2)], btype="band", output="sos")


def covs_v(e, bands, delay=None):
    x = np.asarray(e, np.float64); x = x - x.mean(0)
    out, ltr = [], []
    for lo, hi in bands:
        yy = _sg.sosfiltfilt(_sos(lo, hi), x, axis=0)
        C = yy.T @ yy / len(yy); tr = np.trace(C)
        out.append(C / tr + 1e-5 / 8 * np.eye(8)); ltr.append(np.log(tr + 1e-12))
    D = None
    if delay:
        b = _sg.sosfiltfilt(_sos(20, 100), x, axis=0); L = max(delay)
        zz = np.concatenate([b[L - d: len(b) - d] for d in delay], 1)
        C = zz.T @ zz / len(zz); D = C / np.trace(C) + 1e-5 / C.shape[0] * np.eye(C.shape[0])
    return np.stack(out), np.array(ltr), D


F = pd.DataFrame([emg_features(e) for e in emg])
SEL = [c for c in F.columns if c.startswith(("lrel", "drel", "bp", "mnf", "wlr", "mob", "comp", "zc", "lowratio", "sdft", "th_slope"))]
r5 = [covs_v(e, FIVE, (0, 2, 4)) for e in emg]
C5 = np.stack([q[0] for q in r5]); L5 = np.stack([q[1] for q in r5]); CD = np.stack([q[2] for q in r5])[:, None]
C8 = np.stack([covs_v(e, EIGHT)[0] for e in emg])
log("features done", F.shape, len(SEL))

sessions = np.unique(sess)[:2] if SMOKE else np.unique(sess)
TF = {}  # per-fold tangent features, computed once
for s in sessions:
    a = sess != s
    tf = lambda C: tangent_global(C, [log_mean_stack(C[a, k]) for k in range(C.shape[1])])
    TF[s] = dict(T5=tf(C5), T8=tf(C8), TD=tf(CD))
log("tangent done")

INPUTS = {
    "T5": lambda s: TF[s]["T5"],
    "T5+L": lambda s: np.hstack([TF[s]["T5"], L5]),
    "T8": lambda s: TF[s]["T8"],
    "T5+D": lambda s: np.hstack([TF[s]["T5"], TF[s]["TD"]]),
    "T5+sel": lambda s: np.hstack([TF[s]["T5"], F[SEL].values]),
    "T5+sel+L": lambda s: np.hstack([TF[s]["T5"], F[SEL].values, L5]),
    "T8+sel+L": lambda s: np.hstack([TF[s]["T8"], F[SEL].values, L5]),
}
OOF, REP = {}, {}


def run(name, inp, kind, **kw):
    P = np.zeros((len(y), 6))
    for s in sessions:
        X = np.nan_to_num(INPUTS[inp](s)).astype(np.float32)
        a, b = sess != s, (sess == s) & c0
        if kind == "lgb":
            if not kw.get("aug", True):
                a = a & c0
            m = lgb.LGBMClassifier(**dict(PRM, **kw.get("prm", {})), random_state=0).fit(X[a], y[a])
            P[b] = m.predict_proba(X[b])
        elif kind == "lr":
            sc = StandardScaler().fit(X[a])
            m = LogisticRegression(C=kw.get("C", 0.05), max_iter=3000, class_weight="balanced").fit(np.clip(sc.transform(X[a]), -6, 6), y[a])
            P[b] = m.predict_proba(np.clip(sc.transform(X[b]), -6, 6))
        elif kind == "icl":
            a = a & c0  # centre windows only as context
            sc = StandardScaler().fit(X[a])
            Xa, Xb = np.clip(sc.transform(X[a]), -6, 6), np.clip(sc.transform(X[b]), -6, 6)
            m = TabICLClassifier(n_estimators=1 if SMOKE else kw.get("nest", 8), device=DEV, random_state=0)
            m.fit(Xa, y[a])
            Pb = np.zeros((b.sum(), 6)); Pb[:, m.classes_] = m.predict_proba(Xb); P[b] = Pb
    OOF[name] = P; REP[name] = score(P)
    log(f"{name:24s} all/bal {REP[name]}")


for inp in ["T5", "T5+L", "T8", "T5+D", "T5+sel", "T5+sel+L", "T8+sel+L"]:
    run(f"lgb_{inp}", inp, "lgb")
run("lgb_T5+sel+L_noaug", "T5+sel+L", "lgb", aug=False)
run("lgb_T5+sel+L_big", "T5+sel+L", "lgb", prm=dict(n_estimators=1200, learning_rate=0.015, colsample_bytree=0.25))
run("lr_T5", "T5", "lr")
run("lr_T5+D", "T5+D", "lr")
run("lr_T5+sel+L", "T5+sel+L", "lr", C=0.02)

try:
    import torch
    from tabicl import TabICLClassifier
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    log("tabicl device", DEV)
    run("icl_T5", "T5", "icl", nest=8)
    run("icl_T5+sel+L", "T5+sel+L", "icl", nest=8)
    run("icl_T5+sel+L_n32", "T5+sel+L", "icl", nest=32)
    run("icl_T8+sel+L", "T8+sel+L", "icl", nest=8)
    # CPU latency of one predict(window) with the full 28-session context
    X = np.nan_to_num(INPUTS["T5+sel+L"](sessions[0])).astype(np.float32)
    sc = StandardScaler().fit(X[c0]); Xa = np.clip(sc.transform(X[c0]), -6, 6)
    for nest in (4, 8):
        m = TabICLClassifier(n_estimators=nest, device="cpu", random_state=0).fit(Xa, y[c0])
        m.predict_proba(Xa[:1]); t = time.time()
        for i in range(5):
            m.predict_proba(Xa[i:i + 1])
        REP[f"cpu_sec_per_window_n{nest}"] = round((time.time() - t) / 5, 3)
        log("cpu latency", nest, REP[f"cpu_sec_per_window_n{nest}"])
except Exception as e:
    log("tabicl failed", type(e).__name__, str(e)[:300])

geo = lambda ks: np.exp(np.mean([np.log(OOF[k] + 1e-6) for k in ks], 0))
lg = sorted(REP, key=lambda k: -REP[k][1] if isinstance(REP[k], tuple) else 0)
log("ranking (bal)", [(k, REP[k]) for k in lg if isinstance(REP[k], tuple)][:10])
tops = [k for k in lg if isinstance(REP[k], tuple) and k in OOF]
for n in (2, 3, 4):
    ks = tops[:n]; P = geo(ks); REP["geo_top" + str(n)] = score(P); log("geo", ks, REP["geo_top" + str(n)])
best_lgb = [k for k in tops if k.startswith("lgb")][:1]; best_lr = [k for k in tops if k.startswith("lr")][:1]
best_icl = [k for k in tops if k.startswith("icl")][:1]
for ks in [best_lgb + best_lr, best_lgb + best_icl, best_lgb + best_lr + best_icl]:
    if len(ks) > 1:
        REP["geo " + "+".join(ks)] = score(geo(ks)); log("geo", ks, REP["geo " + "+".join(ks)])
np.savez(f"{OUT}/live_oof.npz", y=y, sess=sess, c0=c0, **OOF)
json.dump({k: list(v) if isinstance(v, tuple) else v for k, v in REP.items()}, open(f"{OUT}/live_report.json", "w"), indent=1)
log("done")
