@echo off
rem SauQadam: локальный сервер (SuperAnimal-Quadruped + модель Zenodo) и страница приложения.
rem Откройте http://127.0.0.1:8765 . Остановить сервер: Ctrl+C в этом окне.
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Нет .venv. Сначала один раз запустите setup.bat ^(установка Python-пакетов, 10-20 минут^).
  pause
  exit /b 1
)
if not exist "models\zenodo_cnn30_aug.onnx" goto :models
if not exist "models\yolov8n-seg.onnx" goto :models
goto :run
:models
where node >nul 2>nul || (echo Нужен Node.js 22+ ^(nodejs.org^) для загрузки моделей в папку models& pause & exit /b 1)
node tools\models.cjs || (pause & exit /b 1)
:run
echo SauQadam: http://127.0.0.1:8765  (первый запуск скачает веса SuperAnimal, около 290 МБ)
start "" /b cmd /c "timeout /t 4 >nul & start http://127.0.0.1:8765"
".venv\Scripts\python.exe" -m uvicorn server.app:app --host 127.0.0.1 --port 8765
