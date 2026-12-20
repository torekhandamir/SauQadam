@echo off
rem SauQadam: локальный сервер (SuperAnimal-Quadruped + модель Zenodo) и страница приложения.
rem Откройте http://127.0.0.1:8765 . Остановить сервер: Ctrl+C в этом окне.
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Нет .venv. Создайте окружение: py -3.12 -m venv .venv
  echo и установите пакеты: .venv\Scripts\python.exe -m pip install -r requirements-train.txt
  exit /b 1
)
if not exist "models\zenodo_cnn30_aug.onnx" (
  echo Нет models\zenodo_cnn30_aug.onnx: его создаёт шаг 2 ^(ml/export.py^), в git он не хранится.
  exit /b 1
)
if not exist "models\yolov8n-seg.onnx" (
  where node >nul 2>nul || (echo Нужен Node.js 22+ для загрузки models\yolov8n-seg.onnx& exit /b 1)
  node tools\models.cjs || exit /b 1
)
echo SauQadam: http://127.0.0.1:8765  (первый запуск скачает веса SuperAnimal, около 290 МБ)
start "" /b cmd /c "timeout /t 4 >nul & start http://127.0.0.1:8765"
".venv\Scripts\python.exe" -m uvicorn server.app:app --host 127.0.0.1 --port 8765
