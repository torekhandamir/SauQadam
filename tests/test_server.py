"""Проверки server/ без DeepLabCut-инференса (быстро). Запуск:
.venv/Scripts/python.exe -m tests.test_server
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from server import pipeline as P

ROOT = Path(__file__).resolve().parents[1]


def test_logistic_matches_step2_fixture():
    """Регрессия на сервере = sklearn шага 2 (те же 40 клипов, что в tests/zenodo_model.test.cjs)."""
    fx = json.loads((ROOT / "tests/fixtures/zenodo_scores.json").read_text(encoding="utf-8"))
    ens = P.Ensemble.__new__(P.Ensemble)
    txt = P.WEIGHTS_JS.read_text(encoding="utf-8").strip()
    ens.w = json.loads(txt.removeprefix("globalThis.zenodoWeights=").removesuffix(";"))
    ens.lr = next(p for p in ens.w["parts"] if p["kind"] == "logistic")
    assert fx["features"] == ens.w["features"]
    for row, s in zip(fx["rows"], fx["scores"]):
        feat = {k: (np.nan if v is None else v) for k, v in zip(fx["features"], row)}
        assert abs(ens.p_lr(feat) - s) < 1e-9


def test_to_pose_marks_missing_like_zenodo():
    raw = np.array([[[10, 20, 0.9], [-1, -1, -1], [5, 5, 0.0]]], float)
    a = P.to_pose(raw)
    assert np.isfinite(a[0, 0, :2]).all() and a[0, 0, 2] == 0.9
    assert np.isnan(a[0, 1:, :2]).all() and (a[0, 1:, 2] == 0).all()


def test_track_keeps_same_cow_and_skips_frames():
    big = np.array([[0, 0, 400, 250, 0.9]])
    other = np.array([[600, 0, 900, 200, 0.95]])
    boxes = [np.vstack([big, other]), None, np.vstack([other, big + [5, 0, 5, 0, 0]]), np.zeros((0, 5))]
    tr = P.track_cow(boxes, max_gap=5)
    assert tr[0, 0] == 0 and tr[2, 0] == 5            # та же корова, а не более уверенная соседняя
    assert np.isnan(tr[1, 0]) and np.isnan(tr[3, 0])
    sl, sq = P.crop_boxes(np.array([[np.nan] * 4, [0, 0, 400, 200], [10, 0, 410, 200], [20, 0, 420, 200], [np.nan] * 4]), 30)
    assert (sl.start, sl.stop) == (1, 4) and len(sq) == 3
    assert np.allclose(sq[:, 2], 400 * P.CROP_MARGIN)  # сторона квадрата по длинной стороне рамки
    img = P.crop_frame(np.full((300, 500, 3), 200, np.uint8), 250, 150, 440)
    assert img.shape == (640, 640, 3) and img[320, 320, 0] == 200 and img[0, 320, 0] == 0  # пропорции, чёрные поля


def test_detector_keyframes_interpolated():
    class FakeDet:
        def inference(self, images):
            n = len(images)
            return [{"bboxes": np.array([[10.0 * i, 0, 100, 50]]), "bbox_scores": np.array([0.9])} if i != 2 else
                    {"bboxes": np.zeros((0, 4)), "bbox_scores": np.zeros(0)} for i in range(n)]
    sa = P.SuperAnimal.__new__(P.SuperAnimal)
    sa.det = FakeDet()
    ctx = sa.boxes([None] * 25, every=10)             # ключевые кадры 0, 10, 20, 24; на 20 коровы нет
    assert np.allclose(ctx[5]["bboxes"][0], [5, 0, 100, 50])
    assert len(ctx[16]["bboxes"]) == 0 and len(ctx[14]["bboxes"]) == 1
    assert np.allclose(ctx[24]["bboxes"][0], [30, 0, 100, 50])


def test_api_health_and_static():
    from fastapi.testclient import TestClient
    from server import app as A
    A.state.update(pipe=None, error="тест")
    c = TestClient(A.app)
    h = c.get("/api/health").json()
    assert h["ok"] is False and h["error"] == "тест"
    assert c.post("/api/jobs", files={"file": ("a.mp4", b"0")}).status_code == 503
    assert c.get("/").status_code == 200 and c.get("/server_client.js").status_code == 200
    assert c.get("/.git/config").status_code == 404 and c.get("/data/README.md").status_code == 404


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
