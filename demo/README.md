# SauQadam: демо-сайт

Статическая страница без сервера и без живой модели: https://sauqadam-demo.vercel.app (проект Vercel `sauqadam-demo`).
Результаты четырёх роликов рассчитаны заранее локальным сервером SauQadam (YOLOv8n-seg → SuperAnimal-Quadruped 39 точек → ансамбль шага 2).

Пересобрать материалы (видео в git не хранятся, `assets/*.mp4` создаются заново):

```powershell
.venv\Scripts\python.exe -m server.pipeline data\demo\screen.mp4 "data\demo\L (4).mp4" "data\demo\N (2).mp4" "data\demo\L (3).mp4" --out .local\demo_runs
.venv\Scripts\python.exe tools\demo_assets.py .local\demo_runs demo\assets "screen=field" "L (4)=yard" "N (2)=barn" "L (3)=pen"
```

`data/demo/`: `L (3)`, `L (4)`, `N (2)` из набора Cattle Lameness Detection (`data/cattlelameness/Data`), `screen.mp4` — запись экрана из `data.demo/`.

Выложить: `cd demo` → `vercel deploy --prod` (папка уже привязана к проекту командой `vercel link --project sauqadam-demo`).
Проверить локально: `.venv\Scripts\python.exe -m http.server 8790 -d demo` и открыть http://127.0.0.1:8790.
