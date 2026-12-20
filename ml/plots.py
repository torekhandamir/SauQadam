"""Графики для презентации в reports/: важность признаков, ROC, матрица ошибок.

.venv/Scripts/python.exe -m ml.plots <модель на признаках> <финальная модель> <cv-эксперимент> ...
"""
from __future__ import annotations

import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_curve, roc_auc_score

from . import run_cv as R
from .data import ROOT
from .features import FEATURES

REP = ROOT / "reports"
SERIES = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

NAMES = {
    "arch_mean": "изгиб спины, среднее", "arch_sd": "изгиб спины, разброс", "arch_range": "изгиб спины, размах",
    "arch_p90": "изгиб спины, 90-й процентиль", "back_tilt_deg": "наклон спины", "back_tilt_sd": "колебания наклона спины",
    "head_height": "высота головы над холкой", "head_bob_amp": "кивание головы, размах", "head_bob_sd": "кивание головы, скорость",
    "withers_bob_amp": "колебания холки", "head_bob_to_withers": "кивание головы / холки",
    "stride_period_s": "период шага", "stride_regularity": "регулярность шага", "front_stride_len": "длина шага, передние",
    "hind_stride_len": "длина шага, задние", "front_lift": "подъём передних копыт", "hind_lift": "подъём задних копыт",
    "duty_front": "доля опоры, передние", "duty_hind": "доля опоры, задние",
    "asym_front_len": "асимметрия шага, передние", "asym_hind_len": "асимметрия шага, задние",
    "asym_front_lift": "асимметрия подъёма, передние", "asym_hind_lift": "асимметрия подъёма, задние",
    "asym_front_duty": "асимметрия опоры, передние", "asym_hind_duty": "асимметрия опоры, задние",
    "phase_dev_front": "сдвиг фаз Л/П, передние", "phase_dev_hind": "сдвиг фаз Л/П, задние",
    "tracking_up": "tracking up (след в след)", "hind_reach": "вынос задних к следу передних",
    "speed_bl_s": "скорость (по шагу)", "cadence_hz": "частота шагов", "jerk_paws": "рывки копыт", "jerk_back": "рывки спины",
    "knee_rom_front": "размах сгибания, передние колени", "knee_rom_hind": "размах сгибания, задние скакательные",
    "asym_knee_rom_front": "асимметрия сгибания, передние", "asym_knee_rom_hind": "асимметрия сгибания, задние",
    "knee_angle_front": "угол передних колен", "knee_angle_hind": "угол задних скакательных",
    "head_angle_deg": "угол головы (опущена < 0)", "head_angle_sd": "колебания угла головы", "head_forward": "вынос головы вперёд",
    "knee_angle_hind_p5": "мин. угол задних скакательных", "asym_knee_angle_front": "разница углов Л/П, передние",
    "asym_knee_angle_hind": "разница углов Л/П, задние", "leg_angle_front": "наклон передних ног",
    "leg_angle_hind": "наклон задних ног", "hind_under": "задние копыта под корпусом", "front_under": "передние копыта под корпусом",
}


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelcolor=TEXT)


def importance(name, top=15):
    """Перестановочная важность (падение ROC AUC) на валидации каждого из 5 блоков."""
    t, d = R.prepare(R.EXPS[name].get("aug", False), ("feat",))
    X = R.feat_matrix(d["feat"])
    imps = []
    for k in range(5):
        tr = R.train_mask(t, R.EXPS[name], k) & t.has_feat.to_numpy()
        m = R.fit_features(R.EXPS[name]["model"], X[tr], t.y.to_numpy()[tr])
        va = (t.cv5.to_numpy() == k) & t.has_feat.to_numpy() & t.lateral_ok.to_numpy()
        r = permutation_importance(m, X[va], t.y.to_numpy()[va], scoring="roc_auc", n_repeats=20, random_state=k, n_jobs=-1)
        imps.append(r.importances_mean)
    imp = pd.DataFrame(imps, columns=FEATURES)
    s = imp.mean().sort_values(ascending=False)
    imp.to_csv(REP / "zenodo_feature_importance.csv", index=False)
    s = s.head(top)[::-1]
    err = imp[s.index].std() / np.sqrt(5)
    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    ax.barh([NAMES.get(k, k) for k in s.index], s.values, xerr=err.values, color=SERIES[0], height=0.6,
            error_kw={"ecolor": TEXT2, "elinewidth": 1, "capsize": 2})
    ax.axvline(0, color=TEXT2, lw=0.8)
    ax.set_xlabel("падение ROC AUC при перемешивании признака\n(среднее по 5 блокам валидации ± ст. ошибка)", color=TEXT)
    ax.set_title(f"Важность признаков походки ({name})", color=TEXT, loc="left", fontsize=11)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    _style(ax)
    fig.tight_layout()
    fig.savefig(REP / "zenodo_feature_importance.png")
    print(s[::-1].round(4).to_string())


def roc(cv_names, test_name=None):
    fig, ax = plt.subplots(figsize=(6.4, 6), dpi=150)
    ax.plot([0, 1], [0, 1], color=TEXT2, lw=0.8, ls="--")
    curves = []
    for i, n in enumerate(cv_names):
        df = pd.read_csv(R.OUT / f"{n}.csv")
        df = df[df.p.notna() & df.lateral_ok]
        fpr, tpr, _ = roc_curve(df.y, df.p)
        curves.append((f"{n} (CV)", fpr, tpr, roc_auc_score(df.y, df.p), SERIES[i], "-"))
    if test_name:
        df = pd.read_csv(ROOT / "experiments" / "test" / f"{test_name}_test_predictions.csv")
        df = df[df.p.notna() & df.lateral_ok]
        fpr, tpr, _ = roc_curve(df.y, df.p)
        curves.append((f"{test_name} (тест)", fpr, tpr, roc_auc_score(df.y, df.p), TEXT, "-"))
    for lab, fpr, tpr, auc, c, ls in curves:
        ax.plot(fpr, tpr, color=c, lw=2, ls=ls, label=f"{lab}: AUC {auc:.3f}")
    ax.set_xlabel("1 − специфичность (доля ложных тревог)", color=TEXT)
    ax.set_ylabel("чувствительность (найдено хромых)", color=TEXT)
    ax.set_title("ROC: клипы с боковым индексом ≥ 0,8", color=TEXT, loc="left", fontsize=11)
    ax.legend(frameon=False, loc="lower right", fontsize=9, labelcolor=TEXT)
    ax.grid(color=GRID, lw=0.6)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    _style(ax)
    fig.tight_layout()
    fig.savefig(REP / "zenodo_roc.png")


def confusion(test_name):
    met = json.loads((ROOT / "experiments" / "test" / f"{test_name}_test_metrics.json").read_text(encoding="utf-8"))
    m = met["without_lateral_lt_0.8"]
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(5.6, 4.8), dpi=150)
    ramp = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#eef4fc", "#257de0"])
    ax.imshow(cm, cmap=ramp, vmin=0, vmax=cm.max() * 1.15)
    for i in range(2):
        for j in range(2):
            row = cm[i].sum()
            ax.text(j, i, f"{cm[i, j]}\n{cm[i, j] / row:.0%} строки", ha="center", va="center", color=TEXT, fontsize=12)
    ax.set_xticks([0, 1], ["здорова", "хромает"]); ax.set_yticks([0, 1], ["здорова", "хромает"])
    ax.set_xlabel("ответ модели", color=TEXT); ax.set_ylabel("метка оценщика", color=TEXT)
    ax.set_title(f"Тест: {test_name}, порог {met['threshold']:.2f}\n"
                 f"BA {m['ba']:.1%}, чувств. {m['sens']:.1%}, специф. {m['spec']:.1%}, n = {m['n']}",
                 color=TEXT, loc="left", fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=TEXT2, labelcolor=TEXT, length=0)
    fig.tight_layout()
    fig.savefig(REP / "zenodo_confusion.png")


if __name__ == "__main__":
    feat_model, final, *cv = sys.argv[1:]
    importance(feat_model)
    roc(cv, final if (ROOT / "experiments" / "test" / f"{final}_test_predictions.csv").exists() else None)
    if (ROOT / "experiments" / "test" / f"{final}_test_metrics.json").exists():
        confusion(final)
