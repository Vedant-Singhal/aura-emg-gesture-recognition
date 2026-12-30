import glob, os, re
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..", "data")
OUT = os.path.join(ROOT, "pq")
os.makedirs(OUT, exist_ok=True)
num = lambda p: int(re.findall(r"_(\d+)\.xlsx", p)[0])
for split in ["train", "test"]:
    for p in sorted(glob.glob(f"{ROOT}/{split}/*.xlsx"), key=num):
        df = pd.read_excel(p, engine="calamine")
        df.to_parquet(f"{OUT}/{split}_{num(p)}.parquet")
        print(split, num(p), df.shape, flush=True)
