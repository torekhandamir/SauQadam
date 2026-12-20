"""Однократная проверка выбранной модели на замороженном тесте.

.venv/Scripts/python.exe -m ml.run_test <эксперимент>
1. Обучает модель эксперимента на всём train (клипы с lateral ≥ 0,8, тот же отбор меток).
2. Порог — лучший по сбалансированной точности на предсказаниях CV5 (experiments/cv/<имя>.csv).
3. Один раз читает тест (sha256 сверяется), считает метрики с клипами lateral < 0,8 и без них.
4. Сохраняет модель для браузера (export.py) и пишет строку в experiments/log.csv.
Повторный запуск запрещён: файл-отметка experiments/test_done.txt.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json

import numpy as np
import pandas as pd

from . import run_cv as R
from .data import ROOT, WIN, clip_table, load_clips, windows
from .evaluate import best_threshold, metrics
from .export import export_model

DONE = ROOT / "experiments" / "test_done.txt"
OUTDIR = ROOT / "experiments" / "test"


def fit_final(name, t, d):
    exp = R.EXPS[name]
    m = t.lateral_ok.to_numpy() & (t.cv5.to_numpy() >= 0)
    sub = exp.get("subset", "all")
    if sub == "clean":
        m &= ~t.noisy.to_numpy()
    elif sub == "agreed":
        m &= t.agreed.to_numpy()
    if exp["model"] == "cnn":
        from .cnn import train_cnn
        idx = np.flatnonzero(m & t.has_seq.to_numpy())
        y_all, seq, aseq = t.y.to_numpy(), d["seq"], d.get("aug_seq")

        def epoch(e):
            rng = np.random.default_rng(99_000 + e)
            Xs, ys, ws = [], [], []
            for i in idx:
                s = seq[i]
                if exp.get("aug") and rng.random() < 0.8 and aseq[i][(j := rng.integers(R.K_AUG))] is not None:
                    s = aseq[i][j].astype(np.float32)
                off = rng.integers(0, min(R.STRIDE, len(s) - WIN + 1)) if exp.get("aug") else 0
                w = windows(s[off:]) if len(s[off:]) >= WIN else windows(s)
                Xs.append(w); ys.append(np.full(len(w), y_all[i])); ws.append(np.full(len(w), 1 / np.sqrt(len(w))))
            return np.concatenate(Xs), np.concatenate(ys).astype(float), np.concatenate(ws)
        return train_cnn(epoch, epochs=exp.get("epochs", 25), seed=0)
    X = R.feat_matrix(d["feat"])
    tr = m & t.has_feat.to_numpy()
    Xtr, ytr, wtr = X[tr], t.y.to_numpy()[tr], np.ones(tr.sum())
    if exp.get("aug"):
        idx = np.flatnonzero(tr)
        Xa = R.feat_matrix([d["aug_feat"][i][j] for i in idx for j in range(R.K_AUG)])
        ya = np.repeat(t.y.to_numpy()[idx], R.K_AUG)
        ok = ~np.isnan(Xa).all(1)
        Xtr = np.vstack([Xtr, Xa[ok]]); ytr = np.concatenate([ytr, ya[ok]])
        wtr = np.full(len(ytr), 1 / (R.K_AUG + 1))
    return R.fit_features(exp["model"], Xtr, ytr, wtr)


def predict(name, model, clips):
    exp = R.EXPS[name]
    if exp["model"] == "cnn":
        from .cnn import predict_windows
        out = []
        for a in clips:
            s = R._seq_one(a)
            out.append(np.nan if s is None else float(predict_windows(model, windows(s)).mean()))
        return np.array(out)
    F = [R._feat_one(a, R.LMIN) for a in clips]
    X = R.feat_matrix(F)
    p = np.full(len(clips), np.nan)
    ok = np.array([f is not None for f in F])
    if ok.any():
        p[ok] = model.predict_proba(X[ok])[:, 1]
    return p


def boot_ci(df, thr, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    g = df.group.unique()
    idx = {k: np.flatnonzero(df.group.to_numpy() == k) for k in g}
    out = {k: [] for k in ("ba", "sens", "spec", "f1", "auc")}
    for _ in range(n):
        s = np.concatenate([idx[k] for k in rng.choice(g, len(g))])
        if len(set(df.y.to_numpy()[s])) < 2:
            continue
        m = metrics(df.y.to_numpy()[s], df.p.to_numpy()[s], thr)
        for k in out:
            out[k].append(m[k])
    return {k: tuple(np.nanpercentile(v, [2.5, 97.5])) for k, v in out.items()}


def report(df, thr, label):
    d = df[df.answered]
    m = metrics(d.y, d.p, thr)
    ci = boot_ci(d, thr)
    m.update({f"{k}_ci": v for k, v in ci.items()})
    m["coverage"] = float(df.answered.mean())
    m["n_all"] = len(df)
    m["groups"] = int(d.group.nunique())
    print(f"  {label:22s} BA {m['ba']:.3f} [{ci['ba'][0]:.3f}-{ci['ba'][1]:.3f}] sens {m['sens']:.3f} spec {m['spec']:.3f} "
          f"F1 {m['f1']:.3f} AUC {m['auc']:.3f} [{ci['auc'][0]:.3f}-{ci['auc'][1]:.3f}] cov {m['coverage']:.3f} n {m['n']} "
          f"TP {m['tp']} TN {m['tn']} FP {m['fp']} FN {m['fn']}")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    a = ap.parse_args()
    assert not DONE.exists(), f"тест уже запускался: {DONE.read_text(encoding='utf-8')}"
    name = a.name
    exps = [name.removeprefix("ens_").split("+")] if name.startswith("ens_") else [[name]]
    parts = exps[0]
    cvdf = pd.read_csv(R.OUT / f"{name}.csv")
    cv_ans = cvdf[cvdf.p.notna() & cvdf.lateral_ok]
    thr = best_threshold(cv_ans.y, cv_ans.p)
    print(f"модель {name}, порог по CV {thr:.2f}")

    need_aug = any(R.EXPS[p].get("aug") for p in parts)
    need = {"seq" if R.EXPS[p]["model"] == "cnn" else "feat" for p in parts}
    t, d = R.prepare(need_aug, tuple(need))
    models = {p: fit_final(p, t, d) for p in parts}

    DONE.write_text(f"{dt.datetime.now().isoformat(timespec='seconds')} {name}\n", encoding="utf-8")
    tt, clips = load_clips("test")                       # sha256 проверяется внутри
    p = np.mean([predict(q, models[q], clips) for q in parts], 0)
    df = tt[["key", "dataset", "video_group", "y", "lateral_ok", "lateral_view_index"]].rename(columns={"video_group": "group"}).assign(p=p)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTDIR / f"{name}_test_predictions.csv", index=False)
    has = df.p.notna()
    print(f"тест: {len(df)} клипов, {df.group.nunique()} групп видео, с ответом модели {int(has.sum())}")
    res = {
        "without_lateral_lt_0.8": report(df.assign(answered=has & df.lateral_ok), thr, "без lateral<0,8"),
        "with_all_clips": report(df.assign(answered=has), thr, "со всеми клипами"),
    }
    for ds in ("standard_cropping", "black_background"):
        s = df[df.dataset == ds]
        res[ds] = report(s.assign(answered=s.p.notna() & s.lateral_ok), thr, ds)
    res["threshold"] = thr
    (OUTDIR / f"{name}_test_metrics.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")

    r, w = res["without_lateral_lt_0.8"], res["with_all_clips"]
    test_str = (f"BA={r['ba']:.3f} [{r['ba_ci'][0]:.3f}-{r['ba_ci'][1]:.3f}]; sens={r['sens']:.3f}; spec={r['spec']:.3f}; "
                f"F1={r['f1']:.3f}; AUC={r['auc']:.3f} [{r['auc_ci'][0]:.3f}-{r['auc_ci'][1]:.3f}]; coverage={r['coverage']:.3f}; n={r['n']}; "
                f"with lateral<0.8: BA={w['ba']:.3f} AUC={w['auc']:.3f} cov={w['coverage']:.3f} n={w['n']}; "
                f"crop BA={res['standard_cropping']['ba']:.3f}; black BA={res['black_background']['ba']:.3f}; thr={thr:.2f}")
    line = list(csv.reader(open(R.LOG, encoding="utf-8")))
    prev = [l for l in line[1:] if l[2].startswith(f"{name} (")]
    row = [dt.date.today().isoformat(), "Zenodo: обучение на всём train (lateral>=0.8), тест заморожен (364 клипа), один запуск",
           f"{name} (финальная)", prev[-1][3] if prev else "", prev[-1][4] if prev else "", test_str]
    with R.LOG.open("a", newline="", encoding="utf-8") as fd:
        csv.writer(fd, lineterminator="\n").writerow(row)
    export_model(name, parts, models, thr, t, d)


if __name__ == "__main__":
    main()
