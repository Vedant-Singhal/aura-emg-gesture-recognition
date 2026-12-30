"""Figures for the write-up. Needs the converted data (python src/convert.py).

Usage: python docs/make_figures.py [path/to/data/pq]
"""
import csv, json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
PQ = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/data/pq"
sys.path.insert(0, f"{ROOT}/live")
from livefeat import _logm_stack, _prep, cov_bands, tangent_global  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#eeeeee"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#c9ced6"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 11,
                     "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
CH = [f"ch{i}" for i in range(1, 9)]
GEST = ["rest", "fist", "open", "point", "pinch", "thumb-up"]


def save(fig, name):
    fig.savefig(f"{HERE}/img/{name}.png", dpi=160, facecolor="white", bbox_inches="tight", pad_inches=.15)
    plt.close(fig)


def clean(ax, *sides):
    ax.spines[list(sides)].set_visible(False); ax.tick_params(length=0)


def windows(k):
    d = pd.read_parquet(f"{PQ}/train_{k}.parquet")
    d = d[d.emg_new == 1].reset_index(drop=True)
    key = d.label_source.astype(str) + "|" + d.label.fillna("NA").astype(str)
    out = []
    for _, g in d[d.label_source == "guided"].groupby((key != key.shift()).cumsum()):
        t = g.t.values; mid = (t[0] + t[-1]) / 2
        w = g[(t >= mid - .7) & (t <= mid + .7)]
        if g.label.iloc[0] in GEST and t[-1] - t[0] >= 1.2 and len(w) >= 100:
            out.append((g.label.iloc[0], w[CH].to_numpy(float)))
    return out


def log_mean(Cs):
    """Log-Euclidean mean. Not livefeat.log_mean, which clips negative log-eigenvalues (see README)."""
    w, V = np.linalg.eigh(_logm_stack(Cs).mean(0))
    return (V * np.exp(w)) @ V.T


def emg():
    W = windows(1)
    fig, axs = plt.subplots(1, 6, figsize=(12, 4.2), sharey=True)
    Y = {g: _prep(next(x for lab, x in W if lab == g))[1] for g in GEST}
    step = 7 * np.median([y.std() for y in Y.values()])
    for ax, g in zip(axs, GEST):
        y = Y[g]; t = np.linspace(0, 1.4, len(y))
        for c in range(8):
            ax.plot(t, y[:, c] - c * step, color=BLUE, lw=.7)
        ax.set_title(g, color=INK, fontsize=12); ax.set_xticks([0, 1]); clean(ax, "top", "right", "left")
    axs[0].set_yticks([-c * step for c in range(8)], CH)
    fig.supxlabel("Seconds", fontsize=11, color=INK)
    fig.suptitle("One 1.4 s window of each gesture, session train_1 (20–100 Hz, same scale)", x=.06, ha="left", color=INK, fontsize=13)
    fig.tight_layout(); save(fig, "emg_windows")


def recentre():
    ks = [1, 5, 18]
    C = {k: np.stack([cov_bands(x) for _, x in windows(k)]) for k in ks}
    allC = np.concatenate(list(C.values()))
    nb = allC.shape[1]
    raw = np.concatenate([tangent_global(C[k], [log_mean(allC[:, b]) for b in range(nb)]) for k in ks])
    rec = np.concatenate([tangent_global(C[k], [log_mean(C[k][:, b]) for b in range(nb)]) for k in ks])
    lab = np.concatenate([[k] * len(C[k]) for k in ks])
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, X, ti in zip(axs, (raw, rec), ("One shared reference", "Each session's own average as reference")):
        X = X - X.mean(0); U, S, _ = np.linalg.svd(X, full_matrices=False); P = U[:, :2] * S[:2]
        for k, col, mk in zip(ks, (BLUE, ORANGE, AQUA), "os^"):
            ax.scatter(*P[lab == k].T, s=44, color=col, marker=mk, edgecolor="white", lw=.8, label=f"train_{k}")
        ax.set_title(ti, loc="left", color=INK, fontsize=12); ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel("First principal component"); ax.set_ylabel("Second principal component")
        clean(ax, "top", "right")
    h, la = axs[0].get_legend_handles_labels()
    fig.legend(h, la, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -.05))
    fig.suptitle("Re-centring pulls sessions together, though not the irregular train_5 (one point per window)", x=.03, ha="left", color=INK, fontsize=13)
    fig.tight_layout(); save(fig, "recentring")


def pipeline():
    steps = [("1.4 s windows", "8 EMG channels\n+ motion"), ("Features", "handcrafted +\ncovariances"),
             ("Normalise", "session z-score,\nre-centring"), ("TabICL", "4–10 most similar\nsessions as context"),
             ("Self-training", "confident labels from\na stronger blend"), ("Decode", "six of each gesture\nper session")]
    fig, ax = plt.subplots(figsize=(13, 2.5)); ax.set(xlim=(0, 13), ylim=(0, 2.5)); ax.axis("off")
    for i, (a, b) in enumerate(steps):
        x = .05 + i * 2.17; off = i in (2, 4, 5)
        ax.add_patch(FancyBboxPatch((x, .55), 1.85, 1.35, boxstyle="round,pad=0,rounding_size=.12", fc="#fdeee5" if off else "#eaf3fd", ec=ORANGE if off else BLUE, lw=1.2))
        ax.text(x + .925, 1.56, a, ha="center", va="center", color=INK, fontsize=11, weight="bold")
        ax.text(x + .925, 1.03, b, ha="center", va="center", color=INK, fontsize=10)
        if i < 5:
            ax.annotate("", (x + 2.15, 1.22), (x + 1.87, 1.22), arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.3))
    ax.text(.05, 2.25, "Offline pipeline", color=INK, fontsize=13)
    ax.text(.05, .2, "Orange steps need the whole session at once, so they can't run on a live, one-window-at-a-time system.", color=INK, fontsize=10.5)
    save(fig, "pipeline")


def cv_steps():
    R = lambda n: json.load(open(f"{ROOT}/results/{n}.json"))
    v = [("LightGBM", R("cv_lightgbm_self_training")["report"]["lst_base"]), ("TabPFN, 6 nearest sessions", R("cv_tabpfn")["report"]["tabpfn_k6_full"]),
         ("TabICL, 10 nearest sessions", R("cv_tabicl_k10_n32")["report"]["icl3_k10_n32"]),
         ("+ self-training on blend labels", R("cv_self_training_teacher")["report"]["txt_k50c"]), ("Final two-model blend", R("cv_final_blend")["cv_hung"])]
    fig, ax = plt.subplots(figsize=(9, 3.3))
    ax.barh([a for a, _ in v], [b for _, b in v], color=[GREY] * 4 + [BLUE], height=.6)
    for i, (_, b) in enumerate(v):
        ax.text(b + .01, i, f"{b:.3f}", va="center", color=INK)
    ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xticks([]); clean(ax, "top", "right", "bottom"); ax.tick_params(axis="y", colors=INK)
    ax.set_title("Leave-one-session-out macro-F1", loc="left", color=INK, fontsize=13)
    save(fig, "cv_steps")


def cv_vs_lb():
    r = [x for x in csv.DictReader(open(f"{ROOT}/results/submissions.csv")) if float(x["cv"]) >= .77]
    cv = np.array([float(x["cv"]) for x in r])
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for ax, c in zip(axs, ("public", "private")):
        s = np.array([float(x[c]) for x in r])
        for x, a, b in zip(r, cv, s):
            hi = {"v5": ORANGE, "v14n": BLUE}.get(x["version"])
            ax.scatter(a, b, s=70, color=hi or GREY, edgecolor="white", zorder=3)
            if hi:
                ax.annotate("v5 (selected)" if x["version"] == "v5" else "v14n (best CV)", (a, b), xytext=(8 if x["version"] == "v5" else -8, 9),
                            textcoords="offset points", ha="left" if x["version"] == "v5" else "right", color=INK)
        ax.set_title(f"{c.capitalize()} leaderboard", loc="left", color=INK, fontsize=12)
        ax.set(xlabel="CV macro-F1", xlim=(.77, .86), ylim=(.75, .9), xticks=[.78, .80, .82, .84]); ax.grid(color=GRID, zorder=0); clean(ax, "top", "right", "left")
    axs[0].set_ylabel("Leaderboard macro-F1")
    fig.suptitle("My seven latest submissions: public pointed the wrong way", x=.03, ha="left", color=INK, fontsize=13)
    fig.tight_layout(); save(fig, "cv_vs_leaderboard")


def live_recall():  # published by the organisers: github.com/pieeg-club/Aura, Kaggle_Challenge
    g = ["rest", "thumb-up", "open", "fist", "point", "pinch"]
    me, win = [62, 11, 24, 9, 18, 2], [62, 40, 26, 16, 18, 11]
    x = np.arange(6); fig, ax = plt.subplots(figsize=(9, 4))
    for o, v, c, l in ((-.2, win, GREY, "Winner"), (.2, me, BLUE, "My model")):
        ax.bar(x + o, v, .37, color=c, label=l)
        for i, b in enumerate(v):
            ax.text(i + o, b + 1, b, ha="center", color=INK, fontsize=10, zorder=4,
                    bbox=dict(fc="white", ec="none", pad=.8))
    ax.axhline(100 / 6, color=MUTED, lw=1, ls="--", zorder=0); ax.text(5.45, 17.8, "chance 17%", ha="right", color=MUTED, fontsize=10)
    ax.set_xticks(x, g); ax.tick_params(axis="x", colors=INK); ax.set_yticks([]); clean(ax, "top", "right", "left")
    ax.legend(frameon=False, loc="upper right"); ax.set_title("Live test: % of trials recognised, per gesture", loc="left", color=INK, fontsize=13)
    save(fig, "live_recall")


if __name__ == "__main__":
    for f in (emg, recentre, pipeline, cv_steps, cv_vs_lb, live_recall):
        f(); print("saved", f.__name__)
