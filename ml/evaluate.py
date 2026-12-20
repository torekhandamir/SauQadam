"""Метрики, выбор порога только на валидации и бутстреп по группам исходных видео."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


def metrics(y, p, thr) -> dict:
    y = np.asarray(y, int)
    yhat = (np.asarray(p) >= thr).astype(int)
    tp = int(((yhat == 1) & (y == 1)).sum()); tn = int(((yhat == 0) & (y == 0)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum()); fn = int(((yhat == 0) & (y == 1)).sum())
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * sens / max(prec + sens, 1e-9)
    auc = roc_auc_score(y, p) if len(set(y)) == 2 else np.nan
    return {"ba": (sens + spec) / 2, "sens": sens, "spec": spec, "f1": f1, "auc": auc,
            "tp": tp, "tn": tn, "fp": fp, "fn": fn, "n": len(y)}


def best_threshold(y, p) -> float:
    """Порог с наибольшей сбалансированной точностью (при равенстве — ближе к 0,5)."""
    s = [(metrics(y, p, t)["ba"], -abs(t - 0.5), t) for t in GRID]
    return max(s)[2]


def crossfit_thresholds(df: pd.DataFrame) -> pd.Series:
    """Для каждого блока порог подбирается на предсказаниях остальных блоков валидации.

    df: колонки y, p, fold. Так оценка на блоке не видит собственный порог.
    """
    thr = {}
    for k in df.fold.unique():
        o = df[df.fold != k]
        thr[k] = best_threshold(o.y, o.p)
    return df.fold.map(thr)


def evaluate(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    """df: y, p, fold, group, answered. Метрики по клипам с ответом и 95% ДИ бутстрепом по группам."""
    cov = df.answered.mean()
    d = df[df.answered].copy()
    d["thr"] = crossfit_thresholds(d)
    yhat = (d.p >= d.thr).astype(int)
    point = _from_pred(d.y.to_numpy(), yhat.to_numpy(), d.p.to_numpy())
    point["coverage"] = cov
    point["thr_final"] = best_threshold(d.y, d.p)
    rng = np.random.default_rng(seed)
    groups = d.group.unique()
    idx = {g: np.flatnonzero(d.group.to_numpy() == g) for g in groups}
    yy, hh, pp = d.y.to_numpy(), yhat.to_numpy(), d.p.to_numpy()
    boot = []
    for _ in range(n_boot):
        s = np.concatenate([idx[g] for g in rng.choice(groups, len(groups))])
        if len(set(yy[s])) < 2:
            continue
        boot.append(_from_pred(yy[s], hh[s], pp[s]))
    for k in ("ba", "sens", "spec", "f1", "auc"):
        v = np.array([b[k] for b in boot])
        point[k + "_lo"], point[k + "_hi"] = np.nanpercentile(v, [2.5, 97.5])
    return point


def _from_pred(y, yhat, p):
    tp = ((yhat == 1) & (y == 1)).sum(); tn = ((yhat == 0) & (y == 0)).sum()
    fp = ((yhat == 1) & (y == 0)).sum(); fn = ((yhat == 0) & (y == 1)).sum()
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1); prec = tp / max(tp + fp, 1)
    return {"ba": (sens + spec) / 2, "sens": sens, "spec": spec,
            "f1": 2 * prec * sens / max(prec + sens, 1e-9),
            "auc": roc_auc_score(y, p) if len(set(y)) == 2 else np.nan,
            "n": len(y), "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn)}


def fmt(r: dict) -> str:
    return (f"BA {r['ba']:.3f} [{r['ba_lo']:.3f}-{r['ba_hi']:.3f}] sens {r['sens']:.3f} spec {r['spec']:.3f} "
            f"F1 {r['f1']:.3f} AUC {r['auc']:.3f} [{r['auc_lo']:.3f}-{r['auc_hi']:.3f}] cov {r['coverage']:.3f} n {r['n']}")
