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


def test_tracks_choose_full_side_cow():
    side = np.array([[0, 100, 400, 330, 0.8]])                 # сбоку: шире, чем выше
    front = np.array([[600, 50, 760, 330, 0.95]])              # спереди: узкая и высокая
    boxes = [np.vstack([side + [10 * t, 0, 10 * t, 0, 0], front]) if t % 3 == 0 else None for t in range(30)]
    boxes[27] = front                                          # боковая корова пропала в конце
    tracks = P.build_tracks(boxes, max_gap=15)
    assert len(tracks) == 2
    tr, info = P.choose_track(tracks, n_yolo=10)
    assert tr is tracks[0] and info[0]["aspect"] > 1.5 > info[1]["aspect"]
    tb = P.track_boxes(tr, 30, 3)
    assert np.allclose(tb[4, :4], [40, 100, 440, 330]) and np.isnan(tb[27, 0])   # интерполяция между запусками YOLO
    assert len(P.nms(np.vstack([side, side + [5, 0, 5, 0, -0.1]]))) == 1


def test_crop_and_box_mapping():
    sl, sq = P.crop_boxes(np.array([[np.nan] * 4, [0, 0, 400, 200], [10, 0, 410, 200], [20, 0, 420, 200], [np.nan] * 4]), 15)
    assert (sl.start, sl.stop) == (1, 4) and len(sq) == 3
    assert np.allclose(sq[:, 2], 400 * P.CROP_MARGIN)  # сторона квадрата по длинной стороне рамки
    img = P.crop_frame(np.full((300, 500, 3), 200, np.uint8), 250, 150, 440)
    assert img.shape == (640, 640, 3) and img[320, 320, 0] == 200 and img[0, 320, 0] == 0  # пропорции, чёрные поля
    xywh = P.box_to_crop(np.array([30, 50, 470, 250]), 250, 150, 440)
    assert np.allclose(xywh, [0, 174.545, 640, 290.909], atol=1e-2)


def test_score_scale_levels():
    from server import score as S
    assert S.to_score(0.0) == 1 and S.to_score(1.0) == 10
    assert S.to_score(0.4399) == 5 and S.to_score(0.44) == 6        # порог шага 2 на границе 5/6
    assert [S.level(s) for s in (3, 4, 6, 7)] == ["normal", "watch", "watch", "lame"]
    assert S.confidence(0.44) == 0 and S.confidence(1.0) == 100 and S.confidence(0.0) == 100
    norms = json.loads(P.NORMS.read_text(encoding="utf-8"))
    r = S.summarize({"probability": 0.8, "quality": 80, "features": {"knee_angle_hind": 135.0, "arch_mean": 0.09,
                                                                     "head_height": -0.2}}, norms)
    assert r["score"] == 9 and r["level"] == "lame" and r["verdict"] == "lame"
    st = {c["key"]: c["status"] for c in r["card"]}
    assert st == {"knee_angle_hind": "lame_side", "arch_mean": "norm", "head_height": "norm"}
    low = S.summarize({"probability": 0.8, "quality": 20}, norms)
    assert low["answered"] is False and low["refusal"] == "low_quality" and low["score"] is None and low["hint"]
    side = S.summarize({"probability": 0.8, "quality": 90, "refusal": "not_side"}, norms)
    assert side["refusal_title"] == "Ракурс не боковой" and "сбоку" in side["hint"]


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
    assert c.get("/config.js").status_code == 200
    # новая страница: стили, сценарий и ролики «Попробовать на примере»
    assert c.get("/site.css").status_code == 200 and c.get("/app.js").status_code == 200
    ex = c.get("/examples/lame-l3.mp4")
    assert ex.status_code == 200 and ex.headers["content-type"] == "video/mp4"
    assert h["max_mb"] == A.MAX_MB and h["max_seconds"] == A.P.MAX_SECONDS


def test_api_limits_queue_and_cors():
    """Лимит размера, очередь «сервер занят», CORS для Vercel по шаблону из переменной окружения."""
    import re

    from fastapi.testclient import TestClient
    from server import app as A
    A.state.update(pipe=object(), error=None)
    c = TestClient(A.app)
    old = A.MAX_BYTES, dict(A.jobs)
    try:
        A.MAX_BYTES = 10
        r = c.post("/api/jobs", files={"file": ("a.mp4", b"0" * 11)})
        assert r.status_code == 413
        A.jobs.update({f"q{i}": {"state": "queued"} for i in range(A.MAX_QUEUE + 1)})
        r = c.post("/api/jobs", files={"file": ("a.mp4", b"0")})
        assert r.status_code == 503 and "занят" in r.json()["detail"]
    finally:
        A.MAX_BYTES = old[0]
        A.jobs.clear()
        A.jobs.update(old[1])
        A.state.update(pipe=None, error="тест")
    # шаблон, который ставит Dockerfile для Space
    docker = (ROOT / "deploy/space/Dockerfile").read_text(encoding="utf-8")
    rx = re.search(r"SAUQADAM_CORS_REGEX='([^']+)'", docker).group(1)
    assert re.fullmatch(rx, "https://sauqadam.vercel.app")
    assert re.fullmatch(rx, "https://sauqadam-git-improve-model-team.vercel.app")
    assert not re.fullmatch(rx, "https://evil.example.com") and not re.fullmatch(rx, "https://sauqadam.vercel.app.evil.com")


def test_job_long_poll():
    """?wait=N держит запрос открытым, пока задача не закончится (Cloud Run не урезает процессор)."""
    import threading
    import time

    from fastapi.testclient import TestClient
    from server import app as A
    c = TestClient(A.app)
    A.jobs["lp"] = {"id": "lp", "state": "running", "stage": "Ставлю точки…", "progress": 0.5, "created": time.time()}
    try:
        threading.Timer(0.6, lambda: A.jobs["lp"].update(state="done", result={"score": 2}, finished=time.time())).start()
        t = time.perf_counter()
        j = c.get("/api/jobs/lp?wait=10").json()
        assert j["state"] == "done" and j["result"] == {"score": 2} and 0.5 < time.perf_counter() - t < 3
        A.jobs["lp"].update(state="running")
        t = time.perf_counter()
        assert c.get("/api/jobs/lp?wait=0.4").json()["state"] == "running" and time.perf_counter() - t >= 0.4
        t = time.perf_counter()
        assert c.get("/api/jobs/lp").json()["state"] == "running" and time.perf_counter() - t < 0.3   # без wait — сразу
        assert A.MAX_WAIT_S <= 30 and c.get("/api/jobs/nope?wait=5").status_code == 404
    finally:
        A.jobs.pop("lp", None)


def test_blocking_load_opens_port_after_models():
    """SAUQADAM_BLOCKING_LOAD=1: к первому запросу модели уже загружены (запуск в Cloud Run)."""
    import time
    import types

    from fastapi.testclient import TestClient
    from server import app as A

    class Fake:
        def __init__(self):
            time.sleep(0.3)
            self.ens = types.SimpleNamespace(w={"experiment": "fake"})
    old = A.Pipeline, A.BLOCKING_LOAD
    A.Pipeline, A.BLOCKING_LOAD = Fake, True
    A.state.update(pipe=None, error=None, loaded_s=None)
    try:
        with TestClient(A.app) as c:          # with — запускает lifespan, как uvicorn
            h = c.get("/api/health").json()
        assert h["ok"] is True and h["model"] == "fake" and h["loaded_s"] >= 0.3
    finally:
        A.Pipeline, A.BLOCKING_LOAD = old
        A.state.update(pipe=None, error="тест", loaded_s=None)


def test_dockerfile_for_cloud_run():
    """Образ для Cloud Run: порт из $PORT, модели до открытия порта, без сети, файл меньше предела 32 МиБ."""
    import re
    docker = (ROOT / "deploy/space/Dockerfile").read_text(encoding="utf-8")
    assert "${PORT:-7860}" in docker and "SAUQADAM_BLOCKING_LOAD=1" in docker
    assert "ENV HF_HUB_OFFLINE=1" in docker and "HF_HUB_OFFLINE=1 python" in docker
    assert int(re.search(r"SAUQADAM_MAX_MB=(\d+)", docker).group(1)) <= 31


def test_space_card_matches_image():
    """Карточка Space: Docker, порт 7860 = порт образа по умолчанию; адрес API строится как у Hugging Face."""
    import sys
    card = (ROOT / "deploy/space/README.md").read_text(encoding="utf-8")
    docker = (ROOT / "deploy/space/Dockerfile").read_text(encoding="utf-8")
    assert "sdk: docker" in card and "app_port: 7860" in card and "${PORT:-7860}" in docker
    sys.path.insert(0, str(ROOT / "tools"))
    import deploy_space
    assert deploy_space.space_url("Zhanmurat46/sauqadam") == "https://zhanmurat46-sauqadam.hf.space"
    assert deploy_space.space_url("a_b/Sau.Qadam") == "https://a-b-sau-qadam.hf.space"


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
