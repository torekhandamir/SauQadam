"""Нормы признаков для карточки результата: server/norms.json.

.venv/Scripts/python.exe -m tools.make_norms
Только train Zenodo (тест не читается), клипы с боковым индексом ≥ 0,8: перцентили у здоровых
и медиана у хромых для трёх главных признаков модели (перестановочная важность шага 2).
Плюс таблица уровней шкалы 1–10 на предсказаниях CV шага 2 (доля хромых по уровням).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ml.data import ROOT
from ml.run_cv import prepare
from server.score import level, to_score

FEATS = ["knee_angle_hind", "arch_mean", "head_height"]


def main():
    t, d = prepare(False, ("feat",))
    ok = t.lateral_ok.to_numpy() & t.has_feat.to_numpy()
    out = {"source": "Zenodo train, lateral>=0.8, клипов: healthy %d, lame %d" % (
        (ok & (t.y == 0)).sum(), (ok & (t.y == 1)).sum()), "features": {}}
    for k in FEATS:
        v = np.array([f[k] if f else np.nan for f in d["feat"]])
        h, l = v[ok & (t.y.to_numpy() == 0)], v[ok & (t.y.to_numpy() == 1)]
        out["features"][k] = {"healthy_p10": np.nanpercentile(h, 10), "healthy_p25": np.nanpercentile(h, 25),
                              "healthy_median": np.nanmedian(h), "healthy_p75": np.nanpercentile(h, 75),
                              "healthy_p90": np.nanpercentile(h, 90), "lame_median": np.nanmedian(l)}
    cv = pd.read_csv(ROOT / "experiments/cv/ens_lr+cnn30_aug.csv")
    cv = cv[cv.lateral_ok & cv.p.notna()]
    s = np.array([to_score(p) for p in cv.p])
    lv = np.array([level(x) for x in s])
    out["cv_levels"] = {k: {"n": int((lv == k).sum()), "lame_share": float(cv.y[lv == k].mean())} for k in ("normal", "watch", "lame")}
    out["cv_scores"] = {int(k): {"n": int((s == k).sum()), "lame_share": float(cv.y[s == k].mean())} for k in range(1, 11)}
    (ROOT / "server" / "norms.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
