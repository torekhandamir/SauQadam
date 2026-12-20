---
title: SauQadam
emoji: 🐄
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
license: other
short_description: Скрининг хромоты коров по боковому видео
---

# SauQadam — сервер

API для страницы SauQadam: видео коровы сбоку → 39 точек DeepLabCut SuperAnimal-Quadruped → признаки походки → балл хромоты 1–10.

- `GET /api/health` — готовность и лимиты (30 с, 50 МБ).
- `POST /api/jobs` (multipart, поле `file`) → `{id}`.
- `GET /api/jobs/{id}` → этап, прогресс, результат.

Видео удаляется сразу после обработки. Это скрининг, не диагноз.
Веса SuperAnimal-Quadruped (DeepLabCut Model Zoo) разрешены только для некоммерческого использования.
Код: https://github.com/torekhandamir/SauQadam
