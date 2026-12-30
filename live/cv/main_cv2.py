
# ============================================================================ round 2: TabICL context/feature variants
# (appended after the common part of main_cv.py: data, features, per-fold tangent, INPUTS, score)
import torch
from tabicl import TabICLClassifier
DEV = "cuda" if torch.cuda.is_available() else "cpu"
log("device", DEV)
FALL = F.columns.tolist()
INPUTS["T5+all+L"] = lambda s: np.hstack([TF[s]["T5"], F[FALL].values, L5])
INPUTS["T5+D+sel+L"] = lambda s: np.hstack([TF[s]["T5"], TF[s]["TD"], F[SEL].values, L5])
prior = np.bincount(y[c0], minlength=6) / c0.sum()
rng0 = np.random.default_rng(0)
REST_KEEP = rng0.random(len(y)) < 0.2  # ~1/5 of rest windows -> about as many as each gesture


def ctx_mask(a, ctx):
    if ctx == "centre":
        return a & c0
    if ctx == "centre_bal":
        return a & c0 & ((y != 0) | REST_KEEP)
    if ctx == "aug":  # gestures: centre + shifted crops (x3); rest: centre only (no shifted rest crops exist)
        return a
    if ctx == "aug_bal":
        return a & ((y != 0) | REST_KEEP | ~c0) & ((y != 0) | c0)
    raise ValueError(ctx)


def run_icl(name, inp, ctx="centre", nest=4, temp=0.9):
    P = np.zeros((len(y), 6)); nctx = []
    for s in sessions:
        X = np.nan_to_num(INPUTS[inp](s)).astype(np.float32)
        a = ctx_mask(sess != s, ctx); b = (sess == s) & c0
        sc = StandardScaler().fit(X[a])
        m = TabICLClassifier(n_estimators=1 if SMOKE else nest, device=DEV, random_state=0, softmax_temperature=temp)
        m.fit(np.clip(sc.transform(X[a]), -6, 6), y[a])
        Pb = np.zeros((b.sum(), 6)); Pb[:, m.classes_] = m.predict_proba(np.clip(sc.transform(X[b]), -6, 6)); P[b] = Pb
        nctx.append(a.sum())
    pc = np.bincount(y[ctx_mask(np.ones(len(y), bool), ctx)], minlength=6); pc = pc / pc.sum()
    OOF[name] = P; OOF[name + "_pc"] = P / pc  # prior-corrected to a balanced class mix
    REP[name] = score(P); REP[name + "_pc"] = score(P / pc)
    log(f"{name:28s} raw {REP[name]}  prior-corr {REP[name + '_pc']}  ctx~{int(np.mean(nctx))}")


run_icl("icl4_base", "T5+sel+L")
run_icl("icl4_bal", "T5+sel+L", ctx="centre_bal")
run_icl("icl4_aug", "T5+sel+L", ctx="aug")
run_icl("icl4_augbal", "T5+sel+L", ctx="aug_bal")
run_icl("icl4_allfeat", "T5+all+L")
run_icl("icl4_delay", "T5+D+sel+L")
run_icl("icl8_base", "T5+sel+L", nest=8)
run_icl("icl4_t07", "T5+sel+L", temp=0.7)
# LightGBM fallback partner for blending
P = np.zeros((len(y), 6))
for s in sessions:
    X = np.nan_to_num(INPUTS["T8+sel+L"](s)).astype(np.float32); a, b = sess != s, (sess == s) & c0
    P[b] = lgb.LGBMClassifier(**PRM, random_state=0).fit(X[a], y[a]).predict_proba(X[b])
OOF["lgb"] = P; OOF["lgb_pc"] = P / prior; REP["lgb_pc"] = score(P / prior); log("lgb_pc", REP["lgb_pc"])
icl = [k for k in REP if k.startswith("icl") and k.endswith("_pc")]
icl.sort(key=lambda k: -REP[k][1])
for k in icl[:3]:
    for w in (0.2, 0.3):
        G = np.exp((1 - w) * np.log(OOF[k] + 1e-9) + w * np.log(OOF["lgb_pc"] + 1e-9))
        REP[f"{k}+lgb{w}"] = score(G); log(f"{k}+lgb{w}", REP[f"{k}+lgb{w}"])
np.savez(f"{OUT}/live_oof2.npz", y=y, sess=sess, c0=c0, **OOF)
json.dump({k: list(v) if isinstance(v, tuple) else v for k, v in REP.items()}, open(f"{OUT}/live_report2.json", "w"), indent=1)
log("done")
