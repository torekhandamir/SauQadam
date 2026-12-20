"""Сравнить позы CattleLameness (server/pipeline.py) с позами Zenodo по трём величинам.

.venv/Scripts/python.exe -m tools.compare_cattle .local/cattle10
Zenodo берётся только из train (тест заморожен и не читается), те же функции ml/:
- длина тела: медиана neck_base→tail_base в пикселях кадра 640×640 (ml.data.normalize, bl);
- период шага: признак stride_period_s (с), изгиб спины: arch_mean (длины тела).
Вывод: таблица перцентилей и строки по каждому видео с перцентилем внутри Zenodo.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from ml.data import lateral_index, load_clips, normalize
from ml.run_cv import prepare

QS = [5, 25, 50, 75, 95]


def _bl_lat(a):
    n = normalize(a)
    return (np.nan, np.nan) if n is None else (n["bl"], lateral_index(n))


def zenodo_train():
    t, clips = load_clips("train")
    bl, lat = map(np.array, zip(*Parallel(n_jobs=4)(delayed(_bl_lat)(a) for a in clips)))
    _, d = prepare(False, ("feat",))
    get = lambda k: np.array([f[k] if f else np.nan for f in d["feat"]])
    return {"body_length_px": bl, "stride_period_s": get("stride_period_s"), "arch_mean": get("arch_mean"),
            "lateral_view_index": lat}


def main(folder):
    runs = []
    for f in sorted(Path(folder).glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        r["name"] = f.stem
        r["label"] = "lame" if f.stem.startswith("L") else "healthy"
        runs.append(r)
    z = zenodo_train()
    cat = {k: np.array([(r.get("features") or {}).get(k, r.get(k, np.nan)) or np.nan for r in runs], float)
           for k in z}
    fmt = lambda v: "—" if not np.isfinite(v) else f"{v:.2f}"
    print("| Величина | Набор | n | p5 | p25 | медиана | p75 | p95 |")
    print("|---|---|---|---|---|---|---|---|")
    for k in z:
        for name, v in (("Zenodo train", z[k]), ("CattleLameness", cat[k])):
            v = v[np.isfinite(v)]
            print(f"| {k} | {name} | {len(v)} | " + " | ".join(fmt(q) for q in np.percentile(v, QS)) + " |")
    print()
    print("| Видео | Метка | к/с | с | p | регр. | CNN | ответ | бок. индекс | длина тела px (перц.) | период шага с (перц.) | изгиб спины (перц.) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for i, r in enumerate(runs):
        if "error" in r:
            print(f"| {r['name']} | {r['label']} | | | ошибка: {r['error']} |||||||")
            continue
        cells = []
        for k in ("body_length_px", "stride_period_s", "arch_mean"):
            v, ref = cat[k][i], z[k][np.isfinite(z[k])]
            cells.append("—" if not np.isfinite(v) else f"{v:.2f} ({100 * np.mean(ref < v):.0f})")
        print(f"| {r['name']} | {r['label']} | {r['fps']:.0f} | {r['duration_s']:.1f} | {fmt(r['probability'] or np.nan)} | "
              f"{fmt(r['p_logistic'] or np.nan)} | {fmt(r['p_cnn'] or np.nan)} | {'да' if r['answered'] else 'нет'} | "
              f"{fmt(r.get('lateral_view_index', np.nan))} | " + " | ".join(cells) + " |")
    tt = [r["timings"]["total_s"] / r["duration_s"] * 10 for r in runs if "timings" in r]
    print(f"\nВремя на 10 с видео: медиана {np.median(tt):.0f} с, от {min(tt):.0f} до {max(tt):.0f} с")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".local/cattle10")
