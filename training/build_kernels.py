"""Assemble one self-contained Kaggle script per experiment: feature code from pipeline.py + tabular_main.py.

Usage: python training/build_kernels.py --user <kaggle-username>
Then:  kaggle kernels push -p build/<mode>
"""
import argparse, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "..", "build")
COMP = "vr-calibration-free-emg-challenge-pieeg"
MODES = {
    "tabpfn": "TabPFN 2.0.9 with all / 6 / 4 nearest sessions",
    "tabicl": "TabICL neighbour-count sweep (gives icl_k4_full, half of the final blend)",
    "tabicl3": "TabICL with 10-15 neighbours, augmentation and raw-feature ablations",
    "tabicl4": "other session-similarity metrics, bagging, feature selection",
    "tabicl_tx": "self-training on TabICL's own labels (gives tx_conf70, used by the teacher)",
    "tabicl_tx2": "self-training on the teacher's labels (gives txt_k50c, half of the final blend)",
    "tree_st": "the same self-training with LightGBM",
}
NEEDS_TEACHER = ("tabicl_tx2", "tree_st")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="YOUR_KAGGLE_USERNAME")
    user = ap.parse_args().user
    head = open(f"{HERE}/pipeline.py", encoding="utf-8").read().split('\nif __name__ == "__main__":')[0]
    main = open(f"{HERE}/tabular_main.py", encoding="utf-8").read()
    pre = ('import os as _os, subprocess as _sp, sys as _sys\n'
           'if "AURA_DATA" not in _os.environ and "__MODE__" != "tree_st":\n'
           '    _sp.run([_sys.executable, "-m", "pip", "install", "-q", "tabicl"], check=False)\n')
    for mode, what in MODES.items():
        d = f"{BUILD}/{mode}"
        os.makedirs(d, exist_ok=True)
        with open(f"{d}/main.py", "w", encoding="utf-8") as f:
            f.write(pre.replace("__MODE__", mode) + head + "\n" + main.replace("__MODE__", mode))
        slug = "aura-emg-" + mode.replace("_", "-")
        json.dump({"id": f"{user}/{slug}", "title": slug, "code_file": "main.py", "language": "python",
                   "kernel_type": "script", "is_private": True, "enable_gpu": mode != "tree_st", "enable_internet": True,
                   "dataset_sources": [f"{user}/aura-emg-teacher"] if mode in NEEDS_TEACHER else [],
                   "competition_sources": [COMP], "kernel_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
        print(f"build/{mode}: {what}")
