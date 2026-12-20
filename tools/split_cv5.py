"""5 блоков StratifiedGroupKFold по группам исходных видео внутри train (тест не читается).

.venv/Scripts/python.exe -I tools/split_cv5.py  ->  data/splits/zenodo_cv5.csv
Сид выбран по составу (наименьший разброс числа клипов и доли lame между блоками), моделей не было.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sp = pd.read_csv(ROOT / "data/splits/zenodo_clips.csv")
tr = sp[sp.split == "train"].reset_index(drop=True)
y = (tr.label == "lame").to_numpy(int)
best = None
for seed in range(200):
    f = np.zeros(len(tr), int)
    for k, (_, va) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(tr, y, tr.video_group)):
        f[va] = k
    n = np.bincount(f, minlength=5)
    lame = np.array([y[f == k].mean() for k in range(5)])
    cost = n.std() / n.mean() + lame.std() * 5
    if best is None or cost < best[0]:
        best = (cost, seed, f)
_, seed, f = best
tr["cv5"] = f
g = tr.groupby("video_group").cv5.agg(["min", "max"])
assert (g["min"] == g["max"]).all()
out = tr.groupby("video_group").cv5.first().reset_index()
out.to_csv(ROOT / "data/splits/zenodo_cv5.csv", index=False, lineterminator="\n")
print("seed", seed)
print(tr.groupby("cv5").agg(clips=("y" if "y" in tr else "label", "size"), lame=("label", lambda s: round((s == "lame").mean(), 3)), groups=("video_group", "nunique")))
