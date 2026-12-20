@echo off
rem SauQadam: установка на новом компьютере (один раз). Нужны Python 3.12 и Node.js 22+.
rem Создаёт .venv, ставит PyTorch CPU и пакеты из requirements-train.txt (~3 ГБ), скачивает модели в models\.
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set PY=
py -3.12 -c "import sys" >nul 2>nul && set PY=py -3.12
if not defined PY python -c "import sys; sys.exit(sys.version_info[:2]!=(3,12))" >nul 2>nul && set PY=python
if not defined PY (
  echo Нужен Python 3.12: https://www.python.org/downloads/release/python-31210/
  echo При установке отметьте "Add python.exe to PATH".
  pause
  exit /b 1
)
where node >nul 2>nul || (echo Нужен Node.js 22+: https://nodejs.org & pause & exit /b 1)
if not exist ".venv\Scripts\python.exe" (
  echo Создаю .venv ...
  %PY% -m venv .venv || (pause & exit /b 1)
)
".venv\Scripts\python.exe" -m pip install --upgrade pip || (pause & exit /b 1)
".venv\Scripts\python.exe" -m pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu || (pause & exit /b 1)
".venv\Scripts\python.exe" -m pip install -r requirements-train.txt || (pause & exit /b 1)
node tools\models.cjs || (pause & exit /b 1)
echo.
echo Готово. Теперь запускайте start_server.bat
pause
