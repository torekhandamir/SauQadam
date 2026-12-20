"""Групповая кросс-валидация (5 блоков по группам исходных видео) только на train.

.venv/Scripts/python.exe -m ml.run_cv gb gb_aug cnn30 ...
Предсказания вне блока -> experiments/cv/<имя>.csv, строка в experiments/log.csv.
Правила: клипы с lateral_view_index < 0,8 не участвуют в обучении; основные метрики —
по клипам с индексом ≥ 0,8 (без индекса — тоже без ответа); отдельно — со всеми клипами.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import pickle
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .augment import augment
from .data import CACHE, ROOT, STRIDE, WIN, ZEN, agreed_label_keys, load_clips, noisy_label_keys, normalize, sequence_channels
from .evaluate import evaluate, fmt
from .features import FEAT_VERSION, FEATURES, gait_features

OUT = ROOT / "experiments" / "cv"
LOG = ROOT / "experiments" / "log.csv"
K_AUG = 6
LMIN = 0.2


# ---------- подготовка (кэш) ----------

def _seq_one(a):
    n = normalize(a)                        # как в статье: пропуск только у не найденных точек
    return sequence_channels(n) if n is not None and len(n["pos"]) >= WIN else None


def _feat_one(a, lmin):
    n = normalize(a, lmin=lmin)
    return gait_features(n) if n is not None else None


def _aug_one(a, seed, k, what, lmin):
    """k аугментированных копий клипа; копия j всегда одна и та же (сид клипа)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(k):
        b = augment(a, rng)
        if what == "seq":
            c = _seq_one(b)
            out.append(None if c is None else c.astype(np.float16))
        else:
            out.append(_feat_one(b, lmin))
    return out


def _cached(name, fn):
    cf = CACHE / name
    if cf.exists():
        return pickle.loads(cf.read_bytes())
    t0 = time.time()
    v = fn()
    cf.write_bytes(pickle.dumps(v))
    print(f"кэш {name}: {time.time() - t0:.0f} с", flush=True)
    return v


def prepare(aug: bool = False, need=("seq", "feat")):
    """Таблица train и словарь кэшей: seq, feat, aug_seq, aug_feat."""
    t, clips = load_clips("train")
    fv = f"v{FEAT_VERSION}_lmin{LMIN}"
    d = {}
    if "seq" in need:
        d["seq"] = _cached("seq30.pkl", lambda: Parallel(n_jobs=-1)(delayed(_seq_one)(a) for a in clips))
        if aug:
            d["aug_seq"] = _cached(f"aug_seq_K{K_AUG}.pkl", lambda: Parallel(n_jobs=-1, batch_size=4)(
                delayed(_aug_one)(a, 1000 + i, K_AUG, "seq", LMIN) for i, a in enumerate(clips)))
    if "feat" in need:
        d["feat"] = _cached(f"feat_{fv}.pkl", lambda: Parallel(n_jobs=-1)(delayed(_feat_one)(a, LMIN) for a in clips))
        if aug:
            d["aug_feat"] = _cached(f"aug_feat_K{K_AUG}_{fv}.pkl", lambda: Parallel(n_jobs=-1, batch_size=4)(
                delayed(_aug_one)(a, 1000 + i, K_AUG, "feat", LMIN) for i, a in enumerate(clips)))
    t = t.copy()
    if "seq" in d:
        t["has_seq"] = [p is not None for p in d["seq"]]
    if "feat" in d:
        t["has_feat"] = [p is not None for p in d["feat"]]
    t["noisy"] = t.key.isin(noisy_label_keys())
    t["agreed"] = t.key.isin(agreed_label_keys())
    return t, d


def feat_matrix(rows):
    return np.array([[r[k] if r else np.nan for k in FEATURES] for r in rows], float)


# ---------- модели ----------

def make_model(kind):
    if kind == "lr":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000))
    if kind == "rf":
        return make_pipeline(SimpleImputer(strategy="median"),
                             RandomForestClassifier(500, min_samples_leaf=10, max_features="sqrt",
                                                    class_weight="balanced_subsample", n_jobs=-1, random_state=0))
    if kind == "gb":
        return make_pipeline(SimpleImputer(strategy="median"),
                             GradientBoostingClassifier(n_estimators=300, learning_rate=0.03, max_depth=3,
                                                        subsample=0.8, min_samples_leaf=10, random_state=0))
    raise ValueError(kind)


def _balanced_weight(y):
    y = np.asarray(y)
    return np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))


def fit_features(kind, X, y, w=None):
    m = make_model(kind)
    sw = _balanced_weight(y) * (1 if w is None else w)
    step = m.steps[-1][0]
    m.fit(X, y, **{f"{step}__sample_weight": sw})
    return m


def run_features(exp, t, d):
    X = feat_matrix(d["feat"])
    p = np.full(len(t), np.nan)
    for k in range(5):
        tr = train_mask(t, exp, k) & t.has_feat.to_numpy()
        Xtr, ytr, wtr = X[tr], t.y.to_numpy()[tr], np.ones(tr.sum())
        if exp.get("aug"):
            idx = np.flatnonzero(tr)
            Xa = feat_matrix([d["aug_feat"][i][j] for i in idx for j in range(K_AUG)])
            ya = np.repeat(t.y.to_numpy()[idx], K_AUG)
            ok = ~np.isnan(Xa).all(1)
            Xtr = np.vstack([Xtr, Xa[ok]]); ytr = np.concatenate([ytr, ya[ok]])
            # каждая копия весит 1/(K+1) клипа, чтобы клип в сумме весил 1
            wtr = np.concatenate([np.full(tr.sum(), 1 / (K_AUG + 1)), np.full(ok.sum(), 1 / (K_AUG + 1))])
        m = fit_features(exp["model"], Xtr, ytr, wtr)
        va = (t.cv5.to_numpy() == k) & t.has_feat.to_numpy()
        p[va] = m.predict_proba(X[va])[:, 1]
    return p


def run_cnn(exp, t, d, seeds=(0,)):
    seq, aseq = d["seq"], d.get("aug_seq")
    from .cnn import predict_windows, train_cnn
    from .data import windows
    p = np.full(len(t), np.nan)
    y_all = t.y.to_numpy()
    for k in range(5):
        tr = np.flatnonzero(train_mask(t, exp, k) & t.has_seq.to_numpy())

        def epoch(e, tr=tr):
            rng = np.random.default_rng(10_000 * k + e)
            Xs, ys, ws = [], [], []
            for i in tr:
                m = seq[i]
                if exp.get("aug") and rng.random() < 0.8:
                    c = aseq[i][rng.integers(K_AUG)]
                    m = c.astype(np.float32) if c is not None else m
                off = rng.integers(0, min(STRIDE, len(m) - WIN + 1)) if exp.get("aug") else 0
                w = windows(m[off:])
                if len(w) == 0:
                    w = windows(m)
                Xs.append(w); ys.append(np.full(len(w), y_all[i])); ws.append(np.full(len(w), 1 / np.sqrt(len(w))))
            return np.concatenate(Xs), np.concatenate(ys).astype(float), np.concatenate(ws)

        va = np.flatnonzero((t.cv5.to_numpy() == k) & t.has_seq.to_numpy())
        pv = np.zeros(len(va))
        for s in seeds:
            model = train_cnn(epoch, epochs=exp.get("epochs", 25), seed=s)
            pv += np.array([predict_windows(model, windows(seq[i])).mean() for i in va]) / len(seeds)
        p[va] = pv
        print(f"  блок {k}: обучено на {len(tr)} клипах", flush=True)
    return p


def run_cnn_npz(exp, t):
    """Повтор статьи: исходные окна .npz (без приведения к 30 к/с)."""
    from .cnn import predict_windows, train_cnn
    keys, Xs = [], []
    for ds in ("standard_cropping", "black_background"):
        z = np.load(ZEN / f"sequences_{ds}.npz")
        Xs.append(z["X"]); keys.append(ds + ":" + z["clip_id"].astype(str))
    X, keys = np.concatenate(Xs), np.concatenate(keys)
    pos = {k: i for i, k in enumerate(t.key)}
    row = np.array([pos.get(k, -1) for k in keys])
    X, row = X[row >= 0], row[row >= 0]          # только train; тест и excluded сюда не попадают
    p = np.full(len(t), np.nan)
    y_all = t.y.to_numpy().astype(float)
    nwin = np.bincount(row, minlength=len(t))
    for k in range(5):
        tr = np.isin(row, np.flatnonzero(train_mask(t, exp, k)))
        Xtr, ytr, wtr = X[tr], y_all[row[tr]], 1 / np.sqrt(nwin[row[tr]])
        model = train_cnn(lambda e: (Xtr, ytr, wtr), epochs=exp.get("epochs", 25), seed=0)
        va = np.isin(row, np.flatnonzero(t.cv5.to_numpy() == k))
        pw = predict_windows(model, X[va])
        s = pd.Series(pw).groupby(row[va]).mean()
        p[s.index.to_numpy()] = s.to_numpy()
        print(f"  блок {k}", flush=True)
    return p


def train_mask(t, exp, k):
    m = (t.cv5.to_numpy() != k) & t.lateral_ok.to_numpy()
    sub = exp.get("subset", "all")
    if sub == "clean":
        m &= ~t.noisy.to_numpy()
    elif sub == "agreed":
        m &= t.agreed.to_numpy()
    return m


EXPS = {
    "cnn_npz": {"model": "cnn_npz", "data": "npz статьи (без 30 к/с)"},
    "cnn30": {"model": "cnn"},
    "cnn30_aug": {"model": "cnn", "aug": True},
    "lr": {"model": "lr"}, "rf": {"model": "rf"}, "gb": {"model": "gb"},
    "lr_aug": {"model": "lr", "aug": True}, "rf_aug": {"model": "rf", "aug": True}, "gb_aug": {"model": "gb", "aug": True},
}
for base in ("gb_aug", "rf_aug", "lr_aug", "cnn30_aug", "gb", "rf", "lr", "cnn30"):
    for sub in ("clean", "agreed"):
        EXPS[f"{base}_{sub}"] = {**EXPS[base], "subset": sub}


def summarize(name, df, exp):
    base = df[["y", "p", "fold", "group"]].copy()
    res = {}
    res["main"] = evaluate(base.assign(answered=df.p.notna() & df.lateral_ok))
    res["all_clips"] = evaluate(base.assign(answered=df.p.notna()))
    for ds in ("standard_cropping", "black_background"):
        sel = df.dataset == ds
        res[ds] = evaluate(base[sel].assign(answered=(df.p.notna() & df.lateral_ok)[sel]), n_boot=500)
    sel = df.agreed
    res["agreed_val"] = evaluate(base[sel].assign(answered=(df.p.notna() & df.lateral_ok)[sel]), n_boot=500)
    for k, r in res.items():
        print(f"  {k:18s} {fmt(r)}")
    return res


def log_row(name, exp, res):
    r, a = res["main"], res["all_clips"]
    feats = ("91 канал x,y,vx,vy,маска(18 точек)+скорость, окна 64" if exp["model"] in ("cnn", "cnn_npz")
             else f"CNN + {len(FEATURES)} признаков походки" if exp["model"].startswith("ensemble")
             else f"{len(FEATURES)} признаков походки")
    aug = "аугм.: зеркало,сдвиг/масштаб,10-30 к/с,выпадение точек,шум" if exp.get("aug") else "без аугм."
    sub = {"all": "все клипы", "clean": "без конфликтных меток", "agreed": "только согласованные"}[exp.get("subset", "all")]
    data = (f"Zenodo train, {exp.get('data', '30 к/с')}, обучение: lateral>=0.8, {sub}; "
            f"CV5 по группам видео, порог по соседним блокам")
    val = (f"BA={r['ba']:.3f} [{r['ba_lo']:.3f}-{r['ba_hi']:.3f}]; sens={r['sens']:.3f}; spec={r['spec']:.3f}; "
           f"F1={r['f1']:.3f}; AUC={r['auc']:.3f} [{r['auc_lo']:.3f}-{r['auc_hi']:.3f}]; coverage={r['coverage']:.3f}; "
           f"n={r['n']}; all_clips BA={a['ba']:.3f} AUC={a['auc']:.3f} cov={a['coverage']:.3f}; "
           f"crop BA={res['standard_cropping']['ba']:.3f}; black BA={res['black_background']['ba']:.3f}; "
           f"agreed_val BA={res['agreed_val']['ba']:.3f}; thr={r['thr_final']:.2f}")
    with LOG.open("a", newline="", encoding="utf-8") as fd:
        csv.writer(fd, lineterminator="\n").writerow([dt.date.today().isoformat(), data, f"{name} ({exp['model']})", f"{feats}; {aug}", val, ""])


def run(name, t, d, log=True, seeds=(0,)):
    exp = EXPS[name]
    t0 = time.time()
    print(f"== {name}", flush=True)
    if exp["model"] == "cnn_npz":
        p = run_cnn_npz(exp, t)
    elif exp["model"] == "cnn":
        p = run_cnn(exp, t, d, seeds)
    else:
        p = run_features(exp, t, d)
    df = t[["key", "dataset", "video_group", "cv5", "y", "lateral_ok", "agreed", "noisy"]].rename(
        columns={"video_group": "group", "cv5": "fold"}).assign(p=p)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False)
    res = summarize(name, df, exp)
    if log:
        log_row(name, exp, res)
    print(f"  {time.time() - t0:.0f} с", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exps", nargs="+")
    ap.add_argument("--nolog", action="store_true")
    ap.add_argument("--ensemble", action="store_true", help="имена вида ens:a+b")
    ap.add_argument("--from-saved", action="store_true", help="только пересчитать метрики по experiments/cv/<имя>.csv")
    a = ap.parse_args()
    if a.ensemble:
        # ens:<a>+<b>: среднее вероятностей двух сохранённых экспериментов, ответ — где есть оба
        for e in a.exps:
            parts = e.split(":", 1)[1].split("+")
            dfs = [pd.read_csv(OUT / f"{x}.csv") for x in parts]
            df = dfs[0].drop(columns="p").assign(p=np.mean([x.p.to_numpy() for x in dfs], 0))
            name = "ens_" + "+".join(parts)
            df.to_csv(OUT / f"{name}.csv", index=False)
            exp = {"model": "ensemble(" + " + ".join(parts) + ")", "aug": any(EXPS[x].get("aug") for x in parts),
                   "subset": EXPS[parts[0]].get("subset", "all")}
            EXPS[name] = exp
            print(f"== {name}")
            res = summarize(name, df, exp)
            if not a.nolog:
                log_row(name, exp, res)
        raise SystemExit
    if a.from_saved:
        for e in a.exps:
            print(f"== {e}")
            res = summarize(e, pd.read_csv(OUT / f"{e}.csv"), EXPS[e])
            if not a.nolog:
                log_row(e, EXPS[e], res)
        raise SystemExit
    need_aug = any(EXPS[e].get("aug") for e in a.exps)
    need = set()
    for e in a.exps:
        m = EXPS[e]["model"]
        need |= {"seq"} if m == "cnn" else set() if m == "cnn_npz" else {"feat"}
    t, d = prepare(need_aug, tuple(need) or ("feat",))
    for e in a.exps:
        run(e, t, d, log=not a.nolog)
