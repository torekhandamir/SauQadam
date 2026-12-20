"""Экспорт выбранной модели для браузера.

Модели на признаках -> JSON (zenodo_weights.js, globalThis.zenodoWeights), считается
функцией score() из zenodo_model.js. 1D-CNN -> ONNX в models/ (в git не попадает).
Сверка: tests/fixtures/zenodo_scores.json — признаки 40 клипов train и оценки Python;
tests/zenodo_model.test.cjs проверяет, что JS даёт те же оценки.
"""
from __future__ import annotations

import json
import platform

import numpy as np
import sklearn

from .data import ROOT
from .features import FEATURES, FEAT_VERSION


def _tree(t, value_fn):
    """sklearn tree_ -> список узлов [признак, порог, левый, правый] или [-1, значение]."""
    nodes = []
    for i in range(t.node_count):
        if t.children_left[i] == -1:
            nodes.append([-1, value_fn(t.value[i])])
        else:
            nodes.append([int(t.feature[i]), float(t.threshold[i]), int(t.children_left[i]), int(t.children_right[i])])
    return nodes


def to_json(pipe) -> dict:
    imp = pipe.steps[0][1]
    est = pipe.steps[-1][1]
    out = {"impute": [float(v) for v in imp.statistics_]}
    kind = type(est).__name__
    if kind == "LogisticRegression":
        sc = pipe.steps[1][1]
        out.update(kind="logistic", mean=sc.mean_.tolist(), scale=sc.scale_.tolist(),
                   coef=est.coef_[0].tolist(), intercept=float(est.intercept_[0]))
    elif kind == "RandomForestClassifier":
        out.update(kind="forest", trees=[_tree(e.tree_, lambda v: float(v[0][1] / v[0].sum())) for e in est.estimators_])
    elif kind == "GradientBoostingClassifier":
        init = est._raw_predict_init(np.zeros((1, len(FEATURES))))[0, 0]
        out.update(kind="boosting", init=float(init), rate=float(est.learning_rate),
                   trees=[_tree(e[0].tree_, lambda v: float(v[0][0])) for e in est.estimators_])
    else:
        raise ValueError(kind)
    # sklearn сравнивает float32(x) <= порог; в JS это Math.fround
    out["float32_split"] = kind != "LogisticRegression"
    return out


def export_cnn(model, path):
    import torch
    model.eval()
    torch.onnx.export(model, torch.zeros(1, 64, 91), str(path), input_names=["windows"], output_names=["logit"],
                      dynamic_axes={"windows": {0: "n"}, "logit": {0: "n"}}, dynamo=False)


def export_model(name, parts, models, thr, t, d):
    meta = {"version": "sauqadam-zenodo-1", "experiment": name, "threshold": thr, "features": FEATURES,
            "feature_version": FEAT_VERSION, "fps": 30, "pose": "DeepLabCut SuperAnimal-Quadruped, 39 точек",
            "target": "Zenodo 24751533: healthy / lame (один оценщик)",
            "python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__,
            "parts": []}
    fixture = None
    for p in parts:
        m = models[p]
        if hasattr(m, "predict_proba"):
            j = to_json(m)
            j["name"] = p
            meta["parts"].append(j)
            from .run_cv import feat_matrix
            X = feat_matrix(d["feat"])
            ok = np.flatnonzero(t.has_feat.to_numpy())[::35][:40]
            fixture = {"part": p, "features": FEATURES, "rows": X[ok].tolist(), "scores": m.predict_proba(X[ok])[:, 1].tolist(),
                       "keys": t.key.to_numpy()[ok].tolist()}
        else:
            (ROOT / "models").mkdir(exist_ok=True)
            path = ROOT / "models" / f"zenodo_{p}.onnx"
            export_cnn(m, path)
            import onnxruntime as ort
            import torch
            x = np.random.default_rng(0).normal(size=(5, 64, 91)).astype(np.float32)
            diff = np.abs(ort.InferenceSession(str(path)).run(None, {"windows": x})[0] - m(torch.from_numpy(x)).detach().numpy()).max()
            assert diff < 1e-4, diff
            print(f"ONNX {path.name}: расхождение с PyTorch {diff:.1e}")
            meta["parts"].append({"kind": "cnn_onnx", "name": p, "file": f"models/{path.name}",
                                  "input": "окна 64 кадра × 91 канал (ml/data.sequence_channels), оценка клипа — среднее sigmoid по окнам"})
    js = "globalThis.zenodoWeights=" + json.dumps(meta, ensure_ascii=False, separators=(",", ":")) + ";\n"
    (ROOT / "zenodo_weights.js").write_text(js, encoding="utf-8")
    if fixture:
        (ROOT / "tests" / "fixtures").mkdir(parents=True, exist_ok=True)
        (ROOT / "tests" / "fixtures" / "zenodo_scores.json").write_text(json.dumps(fixture), encoding="utf-8")
    print("сохранено: zenodo_weights.js", "+ fixture" if fixture else "")
