"""Train the live-test model on ALL 28 training sessions and write live/aura_live/model/.

LightGBM on per-window features (global-reference Riemannian tangent features in 8 bands + gain-invariant
handcrafted features + 5-band log power), 5 seeds averaged. EMG only, no pretrained models, no class
priors at prediction time. Training uses LightGBM's class_weight="balanced" (inverse class frequency of the
training windows) as in the leave-one-session-out CV (macro-F1 0.637, class-balanced 0.624).

Usage: python live/train_final.py
"""
import json, os, shutil, sys, time
import numpy as np
import lightgbm as lgb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from exp_window import load, PRM
from livefeat import window_parts, model_inputs, log_mean_stack, SEL_PREFIX, BANDS, BANDS8

PKG = os.path.join(HERE, "aura_live")
OUT = os.path.join(PKG, "model")
CLASSES = ["rest", "fist", "open", "pinch", "point", "thumb-up"]
INPUT, SEEDS = "T8+sel+L", [0, 1, 2, 3, 4]

if __name__ == "__main__":
    t0 = time.time()
    emg, y, sess, sh = load()  # centre windows + crops shifted by +-0.4 s (gestures)
    parts = window_parts(emg)
    sel = [c for c in parts[0][0] if c.startswith(SEL_PREFIX)]
    refs5 = [log_mean_stack(parts[1][:, k]) for k in range(len(BANDS))]
    refs8 = [log_mean_stack(parts[2][:, k]) for k in range(len(BANDS8))]
    X = np.nan_to_num(model_inputs(parts, refs5, refs8, sel)[INPUT]).astype(np.float32)
    print("inputs", X.shape, f"{time.time()-t0:.0f}s", flush=True)
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    np.savez(os.path.join(OUT, "refs.npz"), **{f"r5_{k}": r for k, r in enumerate(refs5)},
             **{f"r8_{k}": r for k, r in enumerate(refs8)})
    cfg = dict(classes=CLASSES, fs=220.0, sel_cols=sel, lgb=dict(input=INPUT, files=[], params=PRM))
    for sd in SEEDS:
        m = lgb.LGBMClassifier(**PRM, random_state=sd).fit(X, y)
        fn = f"lgb_s{sd}.txt"; m.booster_.save_model(os.path.join(OUT, fn)); cfg["lgb"]["files"].append(fn)
    import scipy, pandas
    cfg["versions"] = dict(lightgbm=lgb.__version__, numpy=np.__version__, scipy=scipy.__version__, pandas=pandas.__version__)
    json.dump(cfg, open(os.path.join(OUT, "config.json"), "w"), indent=1)
    shutil.copy(os.path.join(HERE, "livefeat.py"), os.path.join(PKG, "livefeat.py"))
    print("saved to", OUT, f"{time.time()-t0:.0f}s")
