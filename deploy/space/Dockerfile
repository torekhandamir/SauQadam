# SauQadam: сервер для Google Cloud Run (2 vCPU, 4 ГиБ; tools/deploy_cloudrun.py), подходит и для
# Hugging Face Spaces (tools/deploy_space.py). Собирается из папки, которую готовит deploy_space.stage():
# server/, ml/, zenodo_weights.js, models/zenodo_cnn30_aug.onnx и этот Dockerfile. Веса YOLO и SuperAnimal
# скачиваются при сборке и лежат в образе, поэтому запуск контейнера не ходит в сеть.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    MPLCONFIGDIR=/tmp/matplotlib OMP_NUM_THREADS=2 \
    HF_HOME=/app/.cache/hf TORCH_HOME=/app/.cache/torch \
    SAUQADAM_MAX_MB=30 SAUQADAM_MAX_SECONDS=30 SAUQADAM_MAX_QUEUE=3 SAUQADAM_BLOCKING_LOAD=1 \
    SAUQADAM_CORS_REGEX='^https://sauqadam[a-z0-9-]*\.vercel\.app$'

RUN apt-get update && apt-get install -y --no-install-recommends curl libgomp1 libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

# YOLOv8n-seg (тот же файл и sha256, что tools/models.cjs) и SuperAnimal-Quadruped HRNet-W32
RUN mkdir -p models \
 && curl -fSL --retry 3 -o models/yolov8n-seg.onnx https://huggingface.co/unileon-robotics/YOLO8-ONNX/resolve/main/yolov8n-seg.onnx \
 && echo "9373c971598d799b54e6911e5a665b99653eb0be611471c28ae9dc3676a6a995  models/yolov8n-seg.onnx" | sha256sum -c - \
 && python -c "from deeplabcut.pose_estimation_pytorch.modelzoo.utils import get_super_animal_snapshot_path as g; print(g('superanimal_quadruped','hrnet_w32'))" \
 && chmod -R a+rX /usr/local/lib/python3.12/site-packages/deeplabcut/modelzoo

COPY zenodo_weights.js ./
COPY models/zenodo_cnn30_aug.onnx models/
COPY ml ml
COPY server server

# Проверка при сборке: модели грузятся (если что-то докачивается — останется в /app/.cache),
# а второй раз — без обращений к Hugging Face, как при запуске контейнера
RUN python -c "from server.pipeline import Pipeline; Pipeline(); print('модели загружены')" \
 && HF_HUB_OFFLINE=1 python -c "from server.pipeline import Pipeline; Pipeline(); print('модели загружены без сети')"
ENV HF_HUB_OFFLINE=1

# Space запускает контейнер от пользователя 1000; Cloud Run — от пользователя образа
RUN useradd -m -u 1000 user && chown -R user /app
USER user
ENV HOME=/home/user
EXPOSE 7860
# Cloud Run передаёт порт в $PORT (deploy_cloudrun.py задаёт 7860), Space — 7860 по умолчанию
CMD ["sh", "-c", "exec uvicorn server.app:app --host 0.0.0.0 --port ${PORT:-7860}"]
