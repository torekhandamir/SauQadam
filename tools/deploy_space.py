"""Выкладка сервера SauQadam в Hugging Face Space (Docker, CPU basic).

Нужен вход: .venv/Scripts/hf.exe auth login (токен с правом write).
Запуск:   .venv/Scripts/python.exe tools/deploy_space.py [--space ИМЯ/sauqadam] [--cors https://мой-домен]

Собирает временную папку (Dockerfile и карточка из deploy/space, server/, ml/, zenodo_weights.js,
models/zenodo_cnn30_aug.onnx), создаёт Space, если его нет, и загружает папку одним коммитом.
Сборка образа идёт на стороне Hugging Face (10–20 минут), ход виден на вкладке Logs у Space.
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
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
            raise SystemExit(f"Нет {f}: модель создаёт шаг 2 (ml/export.py)")
        shutil.copy2(src, STAGE / f)
    return STAGE


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", help="ИМЯ/sauqadam; по умолчанию — ваш логин Hugging Face и sauqadam")
    ap.add_argument("--cors", default="", help="дополнительные адреса страницы через запятую (свой домен)")
    ap.add_argument("--dry-run", action="store_true", help="только собрать .local/space")
    a = ap.parse_args()
    path = stage()
    print("Собрано:", path)
    if a.dry_run:
        return
    from huggingface_hub import HfApi
    api = HfApi()
    space = a.space or f"{api.whoami()['name']}/sauqadam"
    api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)
    if a.cors:
        api.add_space_variable(space, "SAUQADAM_CORS_ORIGINS", a.cors)
    api.upload_folder(repo_id=space, repo_type="space", folder_path=str(path),
                      commit_message="SauQadam: сервер (SuperAnimal-Quadruped + модель Zenodo)",
                      delete_patterns=["server/**", "ml/**"])
    host = space.replace("/", "-").replace("_", "-").lower()
    print(f"Space: https://huggingface.co/spaces/{space}")
    print(f"API:   https://{host}.hf.space/api/health")


if __name__ == "__main__":
    main()
