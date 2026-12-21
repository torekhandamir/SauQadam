"""Выкладка сервера SauQadam в Google Cloud Run (CPU, оплата по запросам, бесплатный уровень).

Нужно один раз: gcloud auth login, gcloud config set project ИМЯ_ПРОЕКТА, включённые API
run, cloudbuild, artifactregistry (см. README, раздел «Деплой»).
Запуск:   .venv/Scripts/python.exe tools/deploy_cloudrun.py [--region europe-west1] [--cors https://мой-домен]
          .venv/Scripts/python.exe tools/deploy_cloudrun.py --dry-run   # только собрать папку и показать команды

Что делает:
1. Собирает временную папку, как tools/deploy_space.py: Dockerfile, server/, ml/, zenodo_weights.js,
   models/zenodo_cnn30_aug.onnx.
2. Создаёт репозиторий Artifact Registry «sauqadam» (если его нет) с правилом: хранить 2 последних
   образа, остальные удалять — бесплатно хранится только 0,5 ГиБ.
3. Собирает образ в Cloud Build (машина e2-standard-2 из бесплатных 2500 минут, ~15–25 мин).
4. Выкладывает сервис Cloud Run с настройками ниже и печатает адрес.

Почему такие настройки:
- оплата по запросам (--cpu-throttling): процессор есть, пока открыт запрос. Страница держит
  открытым длинный опрос /api/jobs/{id}?wait=4, а модели грузятся до открытия порта, поэтому
  обработка не замирает. Платим только за время анализа и запуска, простой бесплатен;
- --max-instances 1: задачи хранятся в памяти одного процесса, второй экземпляр вернул бы 404;
- --concurrency 20: опросы и /api/health проходят, пока идёт обработка (ролики всё равно по одному);
- --min-instances 0: в простое экземпляров нет и платить не за что; цена — холодный старт;
- 2 vCPU и 4 ГиБ: локальный замер на 2 потоках — пик 1,5 ГиБ на 10-секундном ролике, запас
  на 30-секундные ролики и файл в памяти (/tmp в Cloud Run хранится в оперативной памяти);
- --timeout 300: загрузка ролика до 30 МБ и запуск контейнера с моделями укладываются с запасом.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deploy_space import stage  # noqa: E402

SERVICE = "sauqadam"
REPO = "sauqadam"
RUN_FLAGS = ["--port", "7860", "--cpu", "2", "--memory", "4Gi", "--cpu-throttling", "--cpu-boost",
             "--min-instances", "0", "--max-instances", "1", "--concurrency", "20", "--timeout", "300",
             "--execution-environment", "gen2", "--allow-unauthenticated"]
CLEANUP = [{"name": "keep-2-latest", "action": {"type": "Keep"}, "mostRecentVersions": {"keepCount": 2}},
           {"name": "delete-older", "action": {"type": "Delete"}, "condition": {"tagState": "any"}}]


def gcloud_path() -> str:
    g = shutil.which("gcloud") or shutil.which("gcloud.cmd")
    if not g:
        raise SystemExit("Не найден gcloud. Установите Google Cloud CLI: https://cloud.google.com/sdk/docs/install")
    return g


def gc(*args, check=True, capture=False) -> subprocess.CompletedProcess:
    cmd = [gcloud_path(), *args]
    print(">", "gcloud", " ".join(args), flush=True)
    return subprocess.run(cmd, check=check, text=True, encoding="utf-8", capture_output=capture)


def value(*args) -> str:
    return subprocess.run([gcloud_path(), *args], text=True, encoding="utf-8", capture_output=True).stdout.strip()


def wait_health(url: str, limit_s: int = 300) -> None:
    """Первый запрос запускает контейнер и модели — замеряем холодный старт."""
    t = time.perf_counter()
    while time.perf_counter() - t < limit_s:
        try:
            with urllib.request.urlopen(url + "/api/health", timeout=limit_s) as r:
                h = json.loads(r.read())
            if h.get("ok"):
                print(f"Сервер готов за {time.perf_counter() - t:.0f} с: модели {h.get('model')}, "
                      f"загрузка моделей {h.get('loaded_s') or 0:.0f} с, лимиты {h['max_mb']} МБ / {h['max_seconds']} с")
                return
            print("Сервер ответил, но не готов:", h)
        except Exception as e:  # 429/503 во время запуска — подождать
            print("Ждём сервер:", e)
        time.sleep(5)
    raise SystemExit(f"Сервер не ответил за {limit_s} с: смотрите журнал в консоли Cloud Run")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--project", help="проект Google Cloud; по умолчанию — из gcloud config")
    ap.add_argument("--region", default="europe-west1", help="регион Tier 1 (бесплатный уровень считается по ценам Tier 1)")
    ap.add_argument("--service", default=SERVICE)
    ap.add_argument("--cors", default="", help="дополнительные адреса страницы через запятую (свой домен)")
    ap.add_argument("--skip-build", action="store_true", help="не собирать образ, выложить последний")
    ap.add_argument("--dry-run", action="store_true", help="только собрать папку и показать команды")
    a = ap.parse_args()

    project = a.project or value("config", "get-value", "project")
    if not project and not a.dry_run:
        raise SystemExit("Не выбран проект: gcloud config set project ИМЯ_ПРОЕКТА")
    project = project or "ПРОЕКТ"
    image = f"{a.region}-docker.pkg.dev/{project}/{REPO}/{a.service}"
    path = stage()
    print("Собрано:", path)
    env_file = path.parent / f"{path.name}_env.yaml"
    env_file.write_text(f"SAUQADAM_CORS_ORIGINS: {json.dumps(a.cors)}\n", encoding="utf-8")
    policy = Path(tempfile.mkdtemp(prefix="sauqadam_policy_")) / "cleanup.json"
    policy.write_text(json.dumps(CLEANUP), encoding="utf-8")
    deploy = ["run", "deploy", a.service, "--image", image, "--region", a.region, "--project", project,
              *RUN_FLAGS, "--env-vars-file", str(env_file), "--quiet"]
    if a.dry_run:
        print("Команды:\n  gcloud builds submit", path, "--tag", image, "--timeout", "3600s", "--project", project)
        print("  gcloud", " ".join(deploy))
        return

    if not value("auth", "list", "--filter=status:ACTIVE", "--format=value(account)"):
        raise SystemExit("Сначала войдите: gcloud auth login")
    if gc("artifacts", "repositories", "describe", REPO, "--location", a.region, "--project", project,
          check=False, capture=True).returncode != 0:
        gc("artifacts", "repositories", "create", REPO, "--repository-format", "docker", "--location", a.region,
           "--project", project, "--description", "SauQadam: образ сервера")
    gc("artifacts", "repositories", "set-cleanup-policies", REPO, "--location", a.region, "--project", project,
       "--policy", str(policy), "--no-dry-run", "--quiet")
    if not a.skip_build:
        t = time.perf_counter()
        gc("builds", "submit", str(path), "--tag", image, "--timeout", "3600s", "--project", project)
        print(f"Образ собран за {(time.perf_counter() - t) / 60:.0f} мин")
    gc(*deploy)
    url = value("run", "services", "describe", a.service, "--region", a.region, "--project", project,
                "--format=value(status.url)")
    print("Адрес сервера:", url)
    wait_health(url)
    print("Дальше: node tools/build_web.cjs --server", url, "и cd .local/sauqadam; vercel deploy --prod --yes")


if __name__ == "__main__":
    main()
