@echo off
setlocal
where node >nul 2>nul || (echo Node.js 22 or newer is required.& exit /b 1)
node tools\models.cjs || exit /b 1
node tools\serve.cjs
