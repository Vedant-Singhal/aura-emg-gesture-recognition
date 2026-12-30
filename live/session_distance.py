"""Why the live score was so much lower than CV: per-session F1 against distance to the most similar other session.

Needs data/pq/feat_train.parquet (python src/features.py) and the live CV output live_oof.npz.
Usage: python live/session_distance.py <live_oof.npz>
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, pairwise_distances

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CUT = 3.5  # sits in the gap between 2.95 and 4.00; chosen after seeing the plot

f = pd.read_parquet(f"{ROOT}/data/pq/feat_train.parquet")
c = f[f["shift"] == 0]
cols = [x for x in f.columns if x.startswith(("lraw", "corr"))] + [f"lrms{i}" for i in range(8)] + [f"mnf{i}" for i in range(8)]
sig = c.groupby("session")[cols].median()
D = pairwise_distances((sig - sig.mean()) / sig.std())
np.fill_diagonal(D, np.inf)

z = np.load(sys.argv[1])
m = z["c0"]
y, sess, pred = z["y"][m], z["sess"][m], z["lgb_T8+sel+L"][m].argmax(1)
t = pd.DataFrame({"session": sig.index, "nearest": sig.index[D.argmin(1)], "distance": D.min(1).round(2)})
t["f1"] = [round(f1_score(y[sess == s], pred[sess == s], average="macro"), 3) for s in t.session]
t = t.sort_values("distance")
t.to_csv(f"{ROOT}/results/live_cv_by_session.csv", index=False)
near, far = t[t.distance < CUT], t[t.distance >= CUT]
print(f"all {f1_score(y, pred, average='macro'):.3f} | near: {len(near)} sessions, mean F1 {near.f1.mean():.2f} | "
      f"far: {len(far)} sessions, mean F1 {far.f1.mean():.2f} | Spearman {t.distance.corr(t.f1, 'spearman'):.2f}")

INK, MUTED = "#191919", "#666666"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 11})
fig, ax = plt.subplots(figsize=(8, 4.5), dpi=160)
ax.scatter(t.distance, t.f1, s=64, color="#257de0", edgecolor="white", linewidth=1.2, zorder=3)
ax.axhline(0.175, color=MUTED, lw=1.2, ls="--", zorder=1)
ax.text(0.08, 0.16, "live test score: 0.175", color=MUTED, ha="left", va="top", fontsize=10)
ax.axvline(CUT, color="#dddddd", lw=1.2, zorder=1)
ax.text(CUT - .12, 1.04, f"{len(near)} sessions, mean {near.f1.mean():.2f}", color=INK, ha="right", va="center")
ax.text(CUT + .12, 1.04, f"{len(far)} sessions, mean {far.f1.mean():.2f}", color=INK, ha="left", va="center")
ax.set(xlim=(0, 8), ylim=(0, 1.1), xlabel="Distance to the most similar other training session",
       ylabel="Macro-F1 on the held-out session")
ax.set_yticks(np.arange(0, 1.01, .2))
ax.grid(axis="y", color="#eeeeee", zorder=0)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(length=0, colors=MUTED)
ax.set_title("The live model did far better on sessions with a near-twin in training", loc="left", color=INK, fontsize=12.5, pad=12)
fig.tight_layout()
fig.savefig(f"{ROOT}/docs/img/session_distance.png")
