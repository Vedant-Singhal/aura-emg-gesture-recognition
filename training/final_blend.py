"""Blend saved kernel outputs into the teacher labels and the final submission. Runs locally in seconds.

Expects the kernel outputs (tab_oof.npy, tab_test.npy, tab_keys.csv, tab_test_meta.csv, tab_report.json) in
<runs>/tabicl, <runs>/tabicl_tx and, for the final step, <runs>/tabicl_tx2.

Usage: python training/final_blend.py teacher --runs runs --out runs/teacher
       python training/final_blend.py final   --runs runs --out runs/final
"""
import argparse, json, os
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score

CLASSES = ["rest", "fist", "open", "pinch", "point", "thumb-up"]
PC = [f"p{i}" for i in range(6)]
BLENDS = {  # (kernel mode, config name, weight)
    "teacher": [("tabicl_tx", "tx_conf70", 0.55), ("tabicl", "icl_k4_full", 0.45)],
    "final": [("tabicl_tx2", "txt_k50c", 0.5), ("tabicl", "icl_k4_full", 0.5)],
}


def load_run(runs, mode, cfg):
    d = f"{runs}/{mode}"
    i = json.load(open(f"{d}/tab_report.json"))["cfg"].index(cfg)
    return (np.load(f"{d}/tab_oof.npy")[i], np.load(f"{d}/tab_test.npy")[i],
            pd.read_csv(f"{d}/tab_keys.csv"), pd.read_csv(f"{d}/tab_test_meta.csv"))


def geo_mean(ps, ws):
    L = sum(w * np.log(p + 1e-6) for p, w in zip(ps, ws))
    P = np.exp(L - L.max(1, keepdims=True))
    return P / P.sum(1, keepdims=True)


def decode(P, sessions):
    """Per session, assign windows to gestures so the guided protocol's counts hold (6 of each, the rest is `rest`)."""
    out = np.empty(len(P), int)
    for s in np.unique(sessions):
        idx = np.where(sessions == s)[0]
        # test_3b is the part of test_3 that does not repeat train_23; it stops after the first thumb-up
        q = {"fist": 6, "open": 6, "pinch": 6, "point": 6, "thumb-up": 1 if s == "test_3b" else 6}
        q["rest"] = len(idx) - sum(q.values())
        slots = np.concatenate([[ci] * q[c] for ci, c in enumerate(CLASSES)]).astype(int)
        r, c = linear_sum_assignment(-np.log(P[idx] + 1e-6)[:, slots])
        out[idx[r]] = slots[c]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=list(BLENDS))
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    parts = [load_run(a.runs, m, c) for m, c, _ in BLENDS[a.which]]
    keys, meta = parts[0][2], parts[0][3]
    assert all(p[2].equals(keys) and p[3].equals(meta) for p in parts), "runs cover different windows"
    w = [x[2] for x in BLENDS[a.which]]
    P, Pt = geo_mean([p[0] for p in parts], w), geo_mean([p[1] for p in parts], w)
    y, sess = keys.label.map(CLASSES.index).values, keys.session.values
    print(f"{a.which}: LOSO macro-F1 {f1_score(y, decode(P, sess), average='macro'):.4f} with protocol counts, "
          f"{f1_score(y, P.argmax(1), average='macro'):.4f} with plain arg-max")
    os.makedirs(a.out, exist_ok=True)
    if a.which == "teacher":
        pd.concat([keys, pd.DataFrame(P, columns=PC)], axis=1).to_csv(f"{a.out}/teacher_v11_oof.csv", index=False)
        pd.concat([meta, pd.DataFrame(Pt, columns=PC)], axis=1).to_csv(f"{a.out}/teacher_v11_test.csv", index=False)
    else:
        g = [CLASSES[i] for i in decode(Pt, meta.session.values)]
        pd.DataFrame({"action_id": meta.action_id, "gesture": g}).sort_values("action_id").to_csv(f"{a.out}/submission.csv", index=False)
    print("wrote", a.out)
