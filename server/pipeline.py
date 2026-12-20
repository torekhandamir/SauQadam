"""Видео -> 39 точек SuperAnimal-Quadruped -> признаки и окна шага 2 -> вероятность хромоты.

Подготовка повторяет Zenodo 24751533 (стандартная обрезка):
1. YOLOv8 ищет корову (COCO 19) примерно 15 раз в секунду; берётся одна корова, рамка ведётся по IoU.
2. Центр и размер рамки сглаживаются скользящим средним (центр 0,5 с, размер 1 с), чтобы
   кадр не дрожал. Кадры до первого и после последнего обнаружения отбрасываются.
3. Квадрат вокруг рамки (сторона = 1,1 × длинная сторона рамки) уменьшается до 640×640,
   пропорции сохраняются, фон остаётся (как в Zenodo: корова по центру, ~70% ширины).
4. DeepLabCut 3.0.2 SuperAnimal-Quadruped: HRNet-W32 + Faster R-CNN ResNet-50 FPN v2,
   одно животное, без адаптации к видео и без порога уверенности. Ради скорости на CPU детектор
   запускается на каждом 10-м кадре, рамки между ними интерполируются (--det-every 1 — как в Zenodo).
5. Дальше ровно шаг 2: ml.data.resample (30 к/с) -> ml.run_cv._seq_one (окна 64×91 для CNN)
   и ml.run_cv._feat_one (49 признаков для регрессии) -> среднее двух вероятностей, порог из
   zenodo_weights.js. Клипы с боковым индексом < 0,8 модель не оценивает (как в обучении).

Запуск без сервера: .venv/Scripts/python.exe -m server.pipeline видео.mp4 [...] --out .local/run
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from ml.data import FPS, KP39, lateral_index, normalize, resample, windows
from ml.run_cv import LMIN, _feat_one, _seq_one

ROOT = Path(__file__).resolve().parents[1]
YOLO_PATH = ROOT / "models" / "yolov8n-seg.onnx"
CNN_PATH = ROOT / "models" / "zenodo_cnn30_aug.onnx"
WEIGHTS_JS = ROOT / "zenodo_weights.js"
CROP = 640
CROP_MARGIN = 1.1
COW = 19
MAX_SECONDS = 60
YOLO_FPS = 15          # YOLO примерно на 15 к/с, между ними рамка интерполируется
DET_EVERY = 10         # Faster R-CNN DeepLabCut на каждом 10-м кадре (см. SuperAnimal.boxes)


# ---------- видео ----------

def read_video(path: str | Path) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("не удалось открыть видео")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not 5 <= fps <= 300:
        fps = 30.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
        if len(frames) > MAX_SECONDS * fps:
            raise ValueError(f"видео длиннее {MAX_SECONDS} с")
    cap.release()
    if len(frames) < 10:
        raise ValueError("в видео меньше 10 кадров")
    return frames, float(fps)


# ---------- YOLOv8: рамка коровы ----------

class CowDetector:
    def __init__(self, path=YOLO_PATH):
        self.s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.inp = self.s.get_inputs()[0]
        _, _, self.h, self.w = self.inp.shape          # 480 × 640

    def __call__(self, frame: np.ndarray, conf=0.3) -> np.ndarray:
        """Рамки коров (N, 5): x0, y0, x1, y1, уверенность — в пикселях кадра."""
        H, W = frame.shape[:2]
        r = min(self.w / W, self.h / H)
        nw, nh = round(W * r), round(H * r)
        ox, oy = (self.w - nw) // 2, (self.h - nh) // 2
        img = np.full((self.h, self.w, 3), 114, np.uint8)
        img[oy:oy + nh, ox:ox + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
        x = img[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        out = self.s.run(None, {self.inp.name: x})[0][0].T     # (A, 116)
        sc = out[:, 4 + COW]
        keep = (sc >= conf) & (out[:, 4:84].argmax(1) == COW)
        b = out[keep]
        if not len(b):
            return np.zeros((0, 5))
        cx, cy, bw, bh = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
        box = np.stack([(cx - bw / 2 - ox) / r, (cy - bh / 2 - oy) / r, (cx + bw / 2 - ox) / r, (cy + bh / 2 - oy) / r,
                        sc[keep]], 1)
        box[:, [0, 2]] = box[:, [0, 2]].clip(0, W)
        box[:, [1, 3]] = box[:, [1, 3]].clip(0, H)
        return box


def _iou(b, ref):
    x0, y0 = np.maximum(b[:, 0], ref[0]), np.maximum(b[:, 1], ref[1])
    x1, y1 = np.minimum(b[:, 2], ref[2]), np.minimum(b[:, 3], ref[3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = lambda q: (q[..., 2] - q[..., 0]) * (q[..., 3] - q[..., 1])
    return inter / (area(b) + area(ref) - inter + 1e-9)


def track_cow(boxes: list[np.ndarray], max_gap: int) -> np.ndarray:
    """Одна корова: сначала самая крупная рамка, дальше — лучшая по IoU с предыдущей.

    Возвращает (T, 4) x0, y0, x1, y1; NaN — корова в кадре не найдена.
    """
    out = np.full((len(boxes), 4), np.nan)
    prev, gap = None, 0
    for t, b in enumerate(boxes):
        if b is None:                       # кадр пропущен (YOLO не на каждом кадре)
            continue
        if not len(b):
            gap += 1
            continue
        if prev is not None and gap <= max_gap:
            iou = _iou(b, prev)
            if iou.max() < 0.1:
                gap += 1
                continue
            k = int(np.argmax(iou * b[:, 4]))
        else:
            k = int(np.argmax((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) * b[:, 4]))
        out[t] = prev = b[k, :4]
        gap = 0
    return out


def _moving_mean(x, k):
    k = max(1, int(k) | 1)
    pad = np.pad(x, (k // 2, k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def crop_boxes(track: np.ndarray, fps: float) -> tuple[slice, np.ndarray]:
    """Сглаженные квадраты (cx, cy, сторона) на отрезке от первого до последнего обнаружения."""
    ok = ~np.isnan(track[:, 0])
    if ok.sum() < 3:
        raise ValueError("корова не найдена")
    i0, i1 = int(np.argmax(ok)), len(ok) - int(np.argmax(ok[::-1]))
    tr = track[i0:i1]
    t = np.arange(len(tr))
    good = ~np.isnan(tr[:, 0])
    tr = np.stack([np.interp(t, t[good], tr[good, j]) for j in range(4)], 1)
    cx, cy = (tr[:, 0] + tr[:, 2]) / 2, (tr[:, 1] + tr[:, 3]) / 2
    side = np.maximum(tr[:, 2] - tr[:, 0], tr[:, 3] - tr[:, 1]) * CROP_MARGIN
    sq = np.stack([_moving_mean(cx, 0.5 * fps), _moving_mean(cy, 0.5 * fps), _moving_mean(side, 1.0 * fps)], 1)
    return slice(i0, i1), sq


def crop_frame(frame, cx, cy, side):
    s = CROP / side
    M = np.array([[s, 0, CROP / 2 - s * cx], [0, s, CROP / 2 - s * cy]], np.float32)
    return cv2.warpAffine(frame, M, (CROP, CROP), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


# ---------- DeepLabCut SuperAnimal-Quadruped ----------

class SuperAnimal:
    def __init__(self, batch_size=8, device="cpu"):
        from deeplabcut.pose_estimation_pytorch.apis.utils import get_inference_runners
        from deeplabcut.pose_estimation_pytorch.config.pose import PoseConfig
        from deeplabcut.pose_estimation_pytorch.modelzoo.utils import get_super_animal_snapshot_path

        sa, model, det = "superanimal_quadruped", "hrnet_w32", "fasterrcnn_resnet50_fpn_v2"
        cfg = PoseConfig.build_for_superanimal_inference(sa, model_name=model, detector_name=det,
                                                          max_individuals=1, device=device)
        assert list(cfg["metadata"]["bodyparts"]) == KP39
        self.pose, self.det = get_inference_runners(
            model_config=cfg, snapshot_path=get_super_animal_snapshot_path(sa, model),
            max_individuals=1, num_bodyparts=len(KP39), num_unique_bodyparts=0,
            batch_size=batch_size, detector_batch_size=batch_size,
            detector_path=get_super_animal_snapshot_path(sa, det))

    def boxes(self, rgb: list[np.ndarray], every: int) -> list[dict]:
        """Faster R-CNN на каждом every-м кадре (и последнем), рамки между ними — линейно.

        На CPU детектор занимает ~4,5 с на кадр, а кадр 640×640 уже ведёт корову, поэтому
        рамка меняется плавно. Если на ключевом кадре корова не найдена, ближние к нему
        кадры остаются без рамки (точки пропущены, как в Zenodo).
        """
        T = len(rgb)
        keys = sorted(set(range(0, T, every)) | {T - 1})
        det = self.det.inference(images=[rgb[k] for k in keys])
        B = np.full((len(keys), 5), np.nan)
        for i, d in enumerate(det):
            if len(d.get("bboxes", [])):
                j = int(np.argmax(d["bbox_scores"]))
                B[i, :4], B[i, 4] = d["bboxes"][j], d["bbox_scores"][j]
        keys = np.array(keys)
        ctx = []
        for t in range(T):
            i1 = int(np.searchsorted(keys, t))
            i0 = i1 if keys[i1] == t else i1 - 1
            a, b = B[i0], B[i1]
            near = a if t - keys[i0] <= keys[i1] - t else b
            if np.isnan(near[0]):
                ctx.append({"bboxes": np.zeros((0, 4)), "bbox_scores": np.zeros(0)})
                continue
            if not np.isnan(a[0]) and not np.isnan(b[0]) and keys[i1] > keys[i0]:
                w = (t - keys[i0]) / (keys[i1] - keys[i0])
                near = a * (1 - w) + b * w
            ctx.append({"bboxes": near[None, :4].copy(), "bbox_scores": near[4:5].copy()})
        return ctx

    def __call__(self, rgb: list[np.ndarray], det_every: int = 10) -> np.ndarray:
        """Кадры 640×640 RGB -> (T, 39, 3) x, y, likelihood; не найдено — как в Zenodo: −1."""
        ctx = self.boxes(rgb, det_every)
        preds = self.pose.inference(images=list(zip(rgb, ctx)))
        out = np.full((len(preds), len(KP39), 3), -1.0)
        for t, p in enumerate(preds):
            bp = p.get("bodyparts")
            if bp is not None and len(bp) and len(ctx[t]["bboxes"]):
                out[t] = bp[0, :, :3]
        return out


def to_pose(raw: np.ndarray) -> np.ndarray:
    """Как ml.data.read_pose: x = y = −1 или likelihood ≤ 0 — пропуск (NaN, likelihood 0)."""
    a = raw.astype(float).copy()
    bad = (a[..., 2] <= 0) | (a[..., 0] < 0) | (a[..., 1] < 0) | ~np.isfinite(a[..., 0])
    a[bad, :2] = np.nan
    a[bad, 2] = 0.0
    return a


# ---------- модель шага 2 ----------

class Ensemble:
    """Среднее вероятностей логистической регрессии (zenodo_weights.js) и CNN (ONNX)."""

    def __init__(self):
        txt = WEIGHTS_JS.read_text(encoding="utf-8").strip()
        self.w = json.loads(re.sub(r"^globalThis\.zenodoWeights=|;$", "", txt))
        self.lr = next(p for p in self.w["parts"] if p["kind"] == "logistic")
        self.cnn = ort.InferenceSession(str(CNN_PATH), providers=["CPUExecutionProvider"])
        self.threshold = float(self.w["threshold"])

    def p_lr(self, feat: dict) -> float:
        p = self.lr
        x = np.array([feat.get(k, np.nan) for k in self.w["features"]], float)
        x = np.where(np.isfinite(x), x, p["impute"])
        z = p["intercept"] + np.sum(np.array(p["coef"]) * (x - np.array(p["mean"])) / np.array(p["scale"]))
        return float(1 / (1 + np.exp(-z)))

    def p_cnn(self, seq: np.ndarray) -> tuple[float, int]:
        w = windows(seq)
        logit = self.cnn.run(None, {"windows": w.astype(np.float32)})[0]
        return float((1 / (1 + np.exp(-logit))).mean()), len(w)


def score_pose(a30: np.ndarray, ens: Ensemble) -> dict:
    """Позы при 30 к/с -> ответ модели и диагностические величины."""
    res = {"answered": False, "probability": None, "verdict": None, "threshold": ens.threshold,
           "p_logistic": None, "p_cnn": None, "n_windows": 0, "reason": None}
    n = normalize(a30)
    if n is None:
        res["reason"] = "корова не найдена больше чем в половине кадров"
        return res
    res["body_length_px"] = n["bl"]
    res["direction"] = "left_to_right" if n["dir"] > 0 else "right_to_left"
    res["lateral_view_index"] = lateral_index(n)
    seq, feat = _seq_one(a30), _feat_one(a30, LMIN)
    if feat is not None:
        res["features"] = feat
        res["p_logistic"] = ens.p_lr(feat)
    if seq is not None:
        res["p_cnn"], res["n_windows"] = ens.p_cnn(seq)
    if res["p_logistic"] is None or res["p_cnn"] is None:
        res["reason"] = "мало кадров ходьбы: нужно не меньше 64 кадров (2,1 с) с найденной коровой и видимым шагом"
        return res
    p = (res["p_logistic"] + res["p_cnn"]) / 2
    res["probability"] = p
    li = res["lateral_view_index"]
    if not (np.isfinite(li) and li >= 0.8):
        res["reason"] = "корова снята не сбоку (боковой индекс < 0,8): на таких видео модель не обучалась"
        return res
    res["answered"] = True
    res["verdict"] = "lame" if p >= ens.threshold else "healthy"
    return res


# ---------- весь конвейер ----------

class Pipeline:
    def __init__(self, det_every: int = DET_EVERY):
        self.det_every = det_every
        self.yolo = CowDetector()
        self.sa = SuperAnimal()
        self.ens = Ensemble()

    def __call__(self, path: str | Path, progress=lambda stage, frac: None, keep: dict | None = None) -> dict:
        t0 = time.perf_counter()
        tm = {}
        frames, fps = read_video(path)
        tm["read_s"] = time.perf_counter() - t0
        progress("Поиск коровы (YOLOv8)", 0.0)
        step = max(1, round(fps / YOLO_FPS))            # рамка всё равно сглаживается за 0,5 с
        boxes = []
        for i, f in enumerate(frames):
            boxes.append(self.yolo(f) if i % step == 0 else None)
            if i % 10 == 0:
                progress("Поиск коровы (YOLOv8)", i / len(frames))
        tr = track_cow(boxes, max_gap=int(fps))
        tm["yolo_s"] = time.perf_counter() - t0 - tm["read_s"]
        sl, sq = crop_boxes(tr, fps)
        progress("Точки SuperAnimal-Quadruped (DeepLabCut)", 0.3)
        t1 = time.perf_counter()
        rgb = [np.ascontiguousarray(crop_frame(f, cx, cy, side)[..., ::-1]) for f, (cx, cy, side) in zip(frames[sl], sq)]
        raw = self.sa(rgb, self.det_every)
        tm["pose_s"] = time.perf_counter() - t1
        a = to_pose(raw)
        a30 = resample(a, fps, FPS).astype(np.float32)
        res = score_pose(a30, self.ens)
        tm["total_s"] = time.perf_counter() - t0
        res.update(fps=fps, frames=len(frames), duration_s=len(frames) / fps, frames_cropped=len(sq),
                   yolo_found=float(np.mean([not np.isnan(tr[i, 0]) for i, b in enumerate(boxes) if b is not None])),
                   pose_found=float(np.mean(~np.isnan(a[..., 0]).all(1))), timings=tm,
                   pose="DeepLabCut 3.0.2 SuperAnimal-Quadruped (HRNet-W32 + Faster R-CNN), 39 точек",
                   model=self.ens.w["experiment"])
        if keep is not None:
            keep.update(raw=raw, crop=sq, crop_slice=(sl.start, sl.stop), fps=fps)
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--out", default=str(ROOT / ".local" / "server_runs"))
    ap.add_argument("--det-every", type=int, default=DET_EVERY, help="Faster R-CNN на каждом N-м кадре (1 — на всех)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    pipe = Pipeline(a.det_every)
    print(f"модели загружены за {time.perf_counter() - t:.1f} с")
    for v in a.videos:
        keep = {}
        try:
            r = pipe(v, keep=keep)
        except Exception as e:                      # одно плохое видео не останавливает прогон
            r = {"error": str(e)}
        r["video"] = str(v)
        stem = Path(v).stem
        (out / f"{stem}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
        if keep:
            np.savez_compressed(out / f"{stem}.npz", raw=keep["raw"], crop=keep["crop"], fps=keep["fps"])
        p = r.get("probability")
        print(f"{stem}: p={p if p is None else round(p, 3)} answered={r.get('answered')} "
              f"{r.get('reason') or r.get('error') or ''} время {r.get('timings', {}).get('total_s', 0):.1f} с")


if __name__ == "__main__":
    main()
