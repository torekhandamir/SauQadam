"""Выкладка сервера SauQadam в Hugging Face Space (Docker, CPU basic: 2 vCPU, 16 ГБ; нужен PRO).

Нужно один раз: подписка PRO на аккаунте Hugging Face и вход с токеном write:
    .venv/Scripts/hf.exe auth login        (токен вставляется в терминал, не в чат)
Запуск:   .venv/Scripts/python.exe tools/deploy_space.py [--space ИМЯ/sauqadam] [--cors https://мой-домен]
          .venv/Scripts/python.exe tools/deploy_space.py --dry-run   # только собрать папку

Что делает:
1. Собирает временную папку: Dockerfile и карточка из deploy/space, server/, ml/, zenodo_weights.js,
   models/zenodo_cnn30_aug.onnx.
2. Создаёт публичный Space (Docker, CPU basic), если его нет, и загружает папку одним коммитом.
3. Ждёт сборки образа на стороне Hugging Face (15–30 минут); при ошибке печатает конец журнала сборки.
4. Ждёт /api/health и печатает адрес сервера и команду сборки страницы.

Space на бесплатном оборудовании засыпает, если им не пользуются; первый запрос будит его.
Страница (server_client.js) шлёт этот запрос сразу при открытии и ждёт до 3 минут.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["zenodo_weights.js", "models/zenodo_cnn30_aug.onnx"]


def stage() -> Path:
    # временная папка вне проекта: папки внутри OneDrive бывают заблокированы синхронизацией
    STAGE = Path(tempfile.mkdtemp(prefix="sauqadam_space_"))
    (STAGE / "models").mkdir(parents=True)
    for f in (ROOT / "deploy" / "space").iterdir():
        shutil.copy2(f, STAGE / f.name)
    for d in ("server", "ml"):
        shutil.copytree(ROOT / d, STAGE / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for f in FILES:
        src = ROOT / f
        if not src.is_file():
            raise SystemExit(f"Нет {f}: запустите setup.bat (модель скачивается из релиза GitHub model-v1)")
        shutil.copy2(src, STAGE / f)
    return STAGE


def space_url(space: str) -> str:
    """ИМЯ/sauqadam -> https://имя-sauqadam.hf.space (так Hugging Face называет поддомен Space)."""
    return "https://" + space.replace("/", "-").replace("_", "-").replace(".", "-").lower() + ".hf.space"


def wait_health(url: str, limit_s: int = 600) -> float:
    """Ждёт, пока /api/health ответит ok (модели загружены). Возвращает секунды ожидания."""
    t = time.perf_counter()
    while time.perf_counter() - t < limit_s:
        try:
            with urllib.request.urlopen(url + "/api/health", timeout=120) as r:
                h = json.loads(r.read())
            if h.get("ok"):
                s = time.perf_counter() - t
                print(f"Сервер готов за {s:.0f} с: модель {h.get('model')}, загрузка моделей {h.get('loaded_s') or 0:.0f} с, "
                      f"лимиты {h['max_mb']} МБ / {h['max_seconds']:.0f} с")
                return s
            print("Сервер ответил, но не готов:", {k: h.get(k) for k in ("loading", "error")})
        except Exception as e:  # 503 или HTML, пока контейнер запускается
            print("Ждём сервер:", str(e)[:120])
        time.sleep(10)
    raise SystemExit(f"Сервер не ответил за {limit_s} с: смотрите вкладку Logs у Space")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--space", help="ИМЯ/sauqadam; по умолчанию — ваш логин Hugging Face и sauqadam")
    ap.add_argument("--cors", default="", help="дополнительные адреса страницы через запятую (свой домен)")
    ap.add_argument("--no-wait", action="store_true", help="не ждать сборки")
    ap.add_argument("--dry-run", action="store_true", help="только собрать папку")
    a = ap.parse_args()
    path = stage()
    print("Собрано:", path)
    if a.dry_run:
        return
    from huggingface_hub import HfApi
    api = HfApi()
    me = api.whoami()
    if me.get("auth", {}).get("accessToken", {}).get("role") not in ("write", "fineGrained"):
        raise SystemExit("Нужен токен с правом write: .venv/Scripts/hf.exe auth login")
    space = a.space or f"{me['name']}/sauqadam"
    if not api.repo_exists(space, repo_type="space") and not me.get("isPro"):
        raise SystemExit(f"На аккаунте {me['name']} нет PRO: без него Hugging Face не создаёт Docker-Space "
                         "на CPU. Оформите PRO на https://huggingface.co/pro и запустите снова.")
    api.create_repo(space, repo_type="space", space_sdk="docker", space_hardware="cpu-basic",
                    private=False, exist_ok=True)
    if a.cors:
        api.add_space_variable(space, "SAUQADAM_CORS_ORIGINS", a.cors)
    t = time.perf_counter()
    api.upload_folder(repo_id=space, repo_type="space", folder_path=str(path),
                      commit_message="SauQadam: сервер (SuperAnimal-Quadruped + модель Zenodo)",
                      delete_patterns=["server/**", "ml/**"])
    url = space_url(space)
    print(f"Space: https://huggingface.co/spaces/{space}\nAPI:   {url}/api/health")
    if a.no_wait:
        return
    print("Hugging Face собирает образ (15–30 минут), ход — на вкладке Logs у Space…")
    time.sleep(30)                                     # дать сборке начаться, иначе виден прошлый статус
    rt = api.wait_for_space(space, timeout=3600, poll_interval=20)
    print(f"Статус Space: {rt.stage} через {(time.perf_counter() - t) / 60:.0f} мин")
    if rt.stage != "RUNNING":
        for line in list(api.fetch_space_logs(space, build=True))[-40:]:
            print(line.rstrip())
        raise SystemExit("Сборка или запуск не удались: конец журнала выше")
    wait_health(url)
    print("Дальше: node tools/build_web.cjs --server", url, "и cd .local/sauqadam; vercel deploy --prod --yes")


if __name__ == "__main__":
    main()
