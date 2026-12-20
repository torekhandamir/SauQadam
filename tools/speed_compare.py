"""Сравнить конвейер шага 3 (Faster R-CNN DLC каждый 10-й кадр, все кадры) с шагом 4 (рамка YOLO, 15 к/с).

.venv/Scripts/python.exe -m tools.speed_compare .local/cattle10 .local/cattle10_v4
Точки обоих прогонов переводятся в координаты исходного кадра, шаг 3 интерполируется на
моменты кадров шага 4. Смещение — по 18 точкам модели, где обе уверенности ≥ 0,5, в долях
длины тела (медиана neck_base→tail_base шага 3 в пикселях кадра).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from ml.data import I18, IDX
from server.pipeline import CROP


def frame_xy(raw, crop):
    s = crop[:, 2:3] / CROP
    x = crop[:, 0:1] + (raw[..., 0] - CROP / 2) * s
    y = crop[:, 1:2] + (raw[..., 1] - CROP / 2) * s
    return np.stack([x, y, raw[..., 2]], -1)


def compare(old_dir: Path, new_dir: Path, name: str) -> dict | None:
    jo = json.loads((old_dir / f"{name}.json").read_text(encoding="utf-8"))
    jn = json.loads((new_dir / f"{name}.json").read_text(encoding="utf-8"))
    out = {"name": name, "p_old": jo.get("probability"), "p_new": jn.get("probability"),
           "t_old": jo["timings"], "t_new": jn["timings"], "dur": jn["duration_s"]}
    if jo["frames"] != jo["frames_cropped"]:
        return out                      # в шаге 3 не сохранено начало обрезки: точки не сравнить
    o, n = np.load(old_dir / f"{name}.npz"), np.load(new_dir / f"{name}.npz")
    po = frame_xy(o["raw"], o["crop"])
    pn = frame_xy(n["raw"], n["crop"])
    tn = n["times"][int(n["crop_start"]):int(n["crop_start"]) + len(pn)]
    to = np.arange(len(po)) / float(o["fps"])
    j = np.clip(np.searchsorted(to, tn), 1, len(to) - 1)
    w = ((tn - to[j - 1]) / (to[j] - to[j - 1]))[:, None, None]
    pi = po[j - 1] * (1 - w) + po[j] * w
    pi[..., 2] = np.minimum(po[j - 1][..., 2], po[j][..., 2])
    a, b = pi[:, I18], pn[:, I18]
    ok = (a[..., 2] >= 0.5) & (b[..., 2] >= 0.5)
    d = np.hypot(a[..., 0] - b[..., 0], a[..., 1] - b[..., 1])[ok]
    nb, tb = IDX["neck_base"], IDX["tail_base"]
    good = (po[:, nb, 2] >= 0.5) & (po[:, tb, 2] >= 0.5)
    bl = float(np.median(np.hypot(*(po[good, nb, :2] - po[good, tb, :2]).T)))
    out.update(shift_median=float(np.median(d) / bl), shift_p90=float(np.percentile(d, 90) / bl), n_points=int(ok.sum()))
    return out


def main(old_dir, new_dir):
    old_dir, new_dir = Path(old_dir), Path(new_dir)
    rows = [compare(old_dir, new_dir, f.stem) for f in sorted(new_dir.glob("*.json")) if (old_dir / f.name).exists()]
    f = lambda v, d=3: "—" if v is None else f"{v:.{d}f}"
    print("| Видео | p шаг 3 | p шаг 4 | Δp | смещение точек, медиана | p90 | время шаг 3, с | время шаг 4, с |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        dp = None if r["p_old"] is None or r["p_new"] is None else r["p_new"] - r["p_old"]
        print(f"| {r['name']} | {f(r['p_old'])} | {f(r['p_new'])} | {f(dp)} | "
              f"{f(r.get('shift_median') and 100 * r['shift_median'], 1)}% | {f(r.get('shift_p90') and 100 * r['shift_p90'], 1)}% | "
              f"{r['t_old']['total_s']:.0f} | {r['t_new']['total_s']:.0f} |")
    for key in ("t_old", "t_new"):
        st = {k: np.median([r[key].get(k, 0) / r["dur"] * 10 for r in rows]) for k in rows[0][key]}
        print(key, "медиана на 10 с видео:", {k: round(float(v), 1) for k, v in st.items()})


if __name__ == "__main__":
    main(*sys.argv[1:3])
