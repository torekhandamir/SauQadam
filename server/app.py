"""Сервер SauQadam (FastAPI): локально на 127.0.0.1:8765 или онлайн в Hugging Face Space (порт 7860).

GET  /api/health      — сервер готов, какие модели загружены, лимиты видео
POST /api/jobs        — видео (multipart, поле file) -> {id}; обработка в фоне, по одному ролику
GET  /api/jobs/{id}   — {state: queued|running|done|error, stage, progress, result, error}
Локально ещё отдаёт страницу приложения (те же файлы, что tools/serve.cjs), чтобы хватало одной команды.

Переменные окружения (значения по умолчанию — для локального запуска):
  SAUQADAM_MAX_MB=200, SAUQADAM_MAX_SECONDS=60 — лимит файла и длительности (в Space: 50 и 30);
  SAUQADAM_CORS_ORIGINS — адреса страниц через запятую, кроме локальных;
  SAUQADAM_CORS_REGEX — шаблон адресов (в Space: превью и прод Vercel);
  SAUQADAM_MAX_QUEUE=3 — сколько роликов может ждать, прежде чем сервер ответит «занят».

Запуск: start_server.bat или .venv/Scripts/python.exe -m uvicorn server.app:app --port 8765
"""
from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time
import traceback
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response

from . import pipeline as P
from .pipeline import ROOT, Pipeline

PORT = 8765
MAX_MB = int(os.environ.get("SAUQADAM_MAX_MB", "200"))
MAX_BYTES = MAX_MB * 1024 * 1024
MAX_QUEUE = int(os.environ.get("SAUQADAM_MAX_QUEUE", "3"))
JOB_TTL_S = 3600                              # результат хранится час, потом удаляется
LOCAL_ORIGINS = ["http://127.0.0.1:8080", "http://localhost:8080", "http://127.0.0.1:8765", "http://localhost:8765"]
CORS_ORIGINS = LOCAL_ORIGINS + [o.strip().rstrip("/") for o in os.environ.get("SAUQADAM_CORS_ORIGINS", "").split(",") if o.strip()]
CORS_REGEX = os.environ.get("SAUQADAM_CORS_REGEX") or None
STATIC = {"index.html", "demo.html", "styles.css", "data.js", "classifier.js", "demo.js", "vision.js",
          "background.js", "gait.js", "stride.js", "weights.js", "diagnostics.js", "video.js", "server_client.js", "config.js",
          "models/ort.min.js", "models/ort-wasm-simd-threaded.wasm", "models/ort-wasm-simd-threaded.mjs",
          "models/yolov8n-seg.onnx", "models/rtmpose-m_ap10k_256.onnx"}
MIME = {"html": "text/html", "css": "text/css", "js": "text/javascript", "mjs": "text/javascript",
        "wasm": "application/wasm"}

state = {"pipe": None, "error": None, "loaded_s": None}
jobs: dict[str, dict] = {}
lock = threading.Lock()                       # одна обработка за раз: CPU занят полностью


def _load():
    t = time.perf_counter()
    try:
        state["pipe"] = Pipeline()
        state["loaded_s"] = time.perf_counter() - t
    except Exception as e:                    # сервер отвечает, но анализ недоступен
        state["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()


@asynccontextmanager
async def lifespan(_app):
    threading.Thread(target=_load, daemon=True).start()   # страница отвечает, пока модели грузятся
    yield


app = FastAPI(title="SauQadam", lifespan=lifespan)
# страница может быть открыта со старого сервера tools/serve.cjs (порт 8080) или с Vercel
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_origin_regex=CORS_REGEX,
                   allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/api/health")
def health():
    return {"ok": state["pipe"] is not None, "loading": state["pipe"] is None and state["error"] is None,
            "error": state["error"], "loaded_s": state["loaded_s"],
            "model": state["pipe"].ens.w["experiment"] if state["pipe"] else None,
            "pose": "DeepLabCut SuperAnimal-Quadruped, 39 точек",
            "max_mb": MAX_MB, "max_seconds": P.MAX_SECONDS, "busy": _waiting()}


def _waiting() -> int:
    return sum(j["state"] in ("queued", "running") for j in jobs.values())


def _forget_old():
    now = time.time()
    for k in [k for k, j in jobs.items() if j.get("finished") and now - j["finished"] > JOB_TTL_S]:
        jobs.pop(k, None)


def _run(job_id: str, path: Path, tmp: Path):
    job = jobs[job_id]

    def progress(stage, frac):
        job.update(stage=stage, progress=round(float(frac), 3))
    try:
        with lock:
            job.update(stage="Читаю видео…")
            job.update(state="running", started=time.time())
            job["result"] = state["pipe"](path, progress=progress)
            job["state"] = "done"
    except Exception as e:
        job.update(state="error", error=str(e))
        traceback.print_exc()
    finally:
        job["finished"] = time.time()
        shutil.rmtree(tmp, ignore_errors=True)    # видео на сервере не хранится


@app.post("/api/jobs")
async def create_job(file: UploadFile = File(...)):
    if state["pipe"] is None:
        raise HTTPException(503, state["error"] or "модели ещё загружаются")
    _forget_old()
    if _waiting() > MAX_QUEUE:
        raise HTTPException(503, "сервер занят другими роликами, попробуйте через минуту")
    tmp = Path(tempfile.mkdtemp(prefix="sauqadam_upload_"))
    path = tmp / ("video" + Path(file.filename or "v.mp4").suffix.lower()[:6])
    size = 0
    with path.open("wb") as f:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > MAX_BYTES:
                shutil.rmtree(tmp, ignore_errors=True)
                raise HTTPException(413, f"файл больше {MAX_MB} МБ")
            f.write(chunk)
    job_id = uuid.uuid4().hex[:12]
    jobs[job_id] = {"id": job_id, "state": "queued", "stage": "В очереди…", "progress": 0.0, "created": time.time()}
    threading.Thread(target=_run, args=(job_id, path, tmp), daemon=True).start()
    return {"id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "нет такой задачи")
    j = dict(jobs[job_id])
    j["elapsed_s"] = (j.get("finished") or time.time()) - j.get("started", j["created"])
    return j


@app.get("/{name:path}")
def static(name: str):
    name = name or "index.html"
    if name == "index.html" and not (ROOT / name).is_file():   # Space: страница живёт на Vercel
        return {"app": "SauQadam", "api": ["/api/health", "/api/jobs"], "max_mb": MAX_MB, "max_seconds": P.MAX_SECONDS}
    if name == "favicon.ico":
        return Response(status_code=204)
    f = ROOT / name
    if name not in STATIC or not f.is_file():
        raise HTTPException(404)
    return FileResponse(f, media_type=MIME.get(name.rsplit(".", 1)[-1], "application/octet-stream"),
                        headers={"Cache-Control": "no-cache"})
