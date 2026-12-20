"""Видео -> 39 точек SuperAnimal-Quadruped -> признаки и окна шага 2 -> балл хромоты 1–10.

Подготовка близка к Zenodo 24751533 (стандартная обрезка), но ускорена для CPU (шаг 4):
1. Кадры берутся по реальным меткам времени на сетке 15 к/с (записи экрана, переменная частота).
2. YOLOv8n-seg (COCO 19 «корова») на каждом 3-м кадре сетки (5 раз в секунду) + NMS. По рамкам
   строятся треки (IoU); если коров несколько, выбирается самый полный и боковой трек.
   Между запусками YOLO рамка интерполируется.
3. Центр и размер рамки сглаживаются (0,5 с и 1 с), квадрат 1,1 × длинная сторона рамки
   уменьшается до 640×640 с сохранением пропорций. Кадр следует за коровой, поэтому
   движущаяся камера не мешает: все признаки считаются относительно тела, а не кадра.
4. SuperAnimal-Quadruped HRNet-W32 (DeepLabCut 3.0.2) на обрезке с рамкой YOLO вместо
   Faster R-CNN DeepLabCut (в шаге 3 он занимал 90% времени).
5. Позы 15 к/с -> ml.data.resample к 30 к/с -> ровно шаг 2: окна 64×91 для CNN и 49 признаков
   для регрессии, среднее вероятностей. Корова справа налево отражается (ml.data.normalize).
6. server/score.py: балл 1–10, уровень, уверенность, качество видео, отказ с подсказкой.

Запуск без сервера: .venv/Scripts/python.exe -m server.pipeline видео.mp4 [...] --out .local/run
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from ml.data import FPS, I18, KP39, lateral_index, normalize, resample, windows
from ml.run_cv import LMIN, _feat_one, _seq_one

from . import score as S

ROOT = Path(__file__).resolve().parents[1]
YOLO_PATH = ROOT / "models" / "yolov8n-seg.onnx"
CNN_PATH = ROOT / "models" / "zenodo_cnn30_aug.onnx"
WEIGHTS_JS = ROOT / "zenodo_weights.js"
NORMS = ROOT / "server" / "norms.json"
CROP = 640
CROP_MARGIN = 1.1
COW = 19
MAX_SECONDS = float(os.environ.get("SAUQADAM_MAX_SECONDS", "60"))   # в Space 30
ANALYSIS_FPS = 15.0     # частота поз; к 30 к/с модели приводит ml.data.resample
YOLO_EVERY = 3          # YOLO на каждом 3-м кадре сетки (5 раз в секунду)


# ---------- видео: кадры по меткам времени ----------

def read_video(path: str | Path, fps_out: float = ANALYSIS_FPS) -> tuple[list[np.ndarray], np.ndarray, dict]:
    """Кадры на равномерной сетке fps_out по реальным меткам времени (ближайший кадр).

    Декодируются все кадры (grab), в память берутся только нужные (retrieve).
    Возвращает кадры BGR, их время на сетке (с) и сведения о файле.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("не удалось открыть видео")
    meta_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    meta_fps = meta_fps if 5 <= meta_fps <= 300 else 30.0
    ts, kept, i = [], {}, 0
    step = 1.0 / fps_out
    while cap.grab():
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        ts.append(t)
        i += 1
        if i > MAX_SECONDS * 300 or t > MAX_SECONDS + 1:
            raise ValueError(f"видео длиннее {MAX_SECONDS:g} с")
    cap.release()
    n = len(ts)
    if n < 10:
        raise ValueError("в видео меньше 10 кадров")
    ts = np.array(ts)
    # метки должны расти; иначе (битые контейнеры) — номер кадра / частота из заголовка
    real = bool(np.all(np.diff(ts) > 0) and ts[-1] > 0)
    if not real:
        ts = np.arange(n) / meta_fps
    ts = ts - ts[0]
    grid = np.arange(0, ts[-1] + 1e-9, step)
    idx = np.unique(np.clip(np.searchsorted(ts, grid), 0, n - 1))
    # ближайший кадр к каждой точке сетки
    pick = []
    for g in grid:
        j = int(np.searchsorted(ts, g))
        j = j if j < n and (j == 0 or ts[j] - g < g - ts[j - 1]) else j - 1
        pick.append(max(j, 0))
    pick = np.array(pick)
    need = set(pick.tolist())
    cap = cv2.VideoCapture(str(path))
    for j in range(n):
        if not cap.grab():
            break
        if j in need:
            ok, f = cap.retrieve()
            if ok:
                kept[j] = f
    cap.release()
    keep = [k for k, j in enumerate(pick) if j in kept]
    frames = [kept[pick[k]] for k in keep]
    dt = np.diff(ts)
    info = {"frames_in_file": n, "fps_header": meta_fps, "timestamps": "из файла" if real else "по частоте заголовка",
            "fps_real": float(1 / np.median(dt)) if len(dt) else meta_fps,
            "fps_variable": bool(real and len(dt) > 2 and np.std(dt) / np.mean(dt) > 0.1),
            "duration_s": float(ts[-1] + (np.median(dt) if len(dt) else 0)), "analysis_fps": fps_out,
            "duplicates": int(len(pick) - len(idx))}
    return frames, grid[keep], info


# ---------- YOLOv8: коровы и треки ----------

def _ort_options():
    """Без «прокрутки» потоков ONNX Runtime: иначе они после YOLO занимают ядра, нужные torch (HRNet)."""
    so = ort.SessionOptions()
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return so


class CowDetector:
    def __init__(self, path=YOLO_PATH):
        self.s = ort.InferenceSession(str(path), _ort_options(), providers=["CPUExecutionProvider"])
        self.inp = self.s.get_inputs()[0]
        _, _, self.h, self.w = self.inp.shape          # 480 × 640

    def __call__(self, frame: np.ndarray, conf=0.3) -> np.ndarray:
        """Рамки коров после NMS (N, 5): x0, y0, x1, y1, уверенность — в пикселях кадра."""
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
        return nms(box)


def _iou(b, ref):
    x0, y0 = np.maximum(b[:, 0], ref[0]), np.maximum(b[:, 1], ref[1])
    x1, y1 = np.minimum(b[:, 2], ref[2]), np.minimum(b[:, 3], ref[3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = lambda q: (q[..., 2] - q[..., 0]) * (q[..., 3] - q[..., 1])
    return inter / (area(b) + area(ref) - inter + 1e-9)


def nms(b: np.ndarray, iou=0.5) -> np.ndarray:
    b = b[np.argsort(-b[:, 4])]
    out = []
    while len(b):
        out.append(b[0])
        b = b[1:][_iou(b[1:], b[0]) < iou] if len(b) > 1 else b[:0]
    return np.array(out)


def build_tracks(boxes: list[np.ndarray | None], max_gap: int) -> list[dict]:
    """Жадное сопоставление по IoU с последней рамкой трека. boxes[t] None — YOLO не запускался."""
    tracks: list[dict] = []
    for t, b in enumerate(boxes):
        if b is None or not len(b):
            continue
        free = list(range(len(b)))
        live = [tr for tr in tracks if t - tr["last"] <= max_gap]
        pairs = sorted(((float(_iou(b[i:i + 1], tr["box"][tr["last"]])[0]), i, k) for k, tr in enumerate(live)
                        for i in free), reverse=True)
        used = set()
        for v, i, k in pairs:
            if v < 0.2 or i in used or live[k]["last"] == t:
                continue
            live[k]["box"][t] = b[i]
            live[k]["last"] = t
            used.add(i)
        for i in free:
            if i not in used:
                tracks.append({"box": {t: b[i]}, "last": t})
    return tracks


def choose_track(tracks: list[dict], n_yolo: int) -> tuple[dict | None, list[dict]]:
    """Самый полный и боковой трек: доля кадров × «боковость» рамки × размер^(1/4).

    Размер весит слабо: крупная корова близко к камере, снятая по диагонали, не должна
    перебивать корову, идущую поперёк кадра. Сбоку рамка ~1,4–2 раза шире высоты.
    """
    if not tracks:
        return None, []
    info = []
    areas = [np.median([(q[2] - q[0]) * (q[3] - q[1]) for q in tr["box"].values()]) for tr in tracks]
    for tr, a in zip(tracks, areas):
        bx = np.array(list(tr["box"].values()))
        aspect = float(np.median((bx[:, 2] - bx[:, 0]) / np.maximum(bx[:, 3] - bx[:, 1], 1)))
        cover = len(bx) / max(n_yolo, 1)
        side = float(np.clip((aspect - 0.9) / 0.5, 0.05, 1.0))
        sc = cover * side * (a / max(areas)) ** 0.25
        info.append({"detections": len(bx), "coverage": round(cover, 2), "aspect": round(aspect, 2), "score": round(float(sc), 3)})
    k = int(np.argmax([i["score"] for i in info]))
    return tracks[k], info


def track_boxes(track: dict, T: int, every: int, max_gap_s: float = 1.0, fps: float = ANALYSIS_FPS) -> np.ndarray:
    """Рамка трека на каждом кадре сетки (T, 5) x0, y0, x1, y1, conf; NaN — коровы нет.

    Между запусками YOLO — линейно; разрывы длиннее max_gap_s остаются пустыми.
    """
    out = np.full((T, 5), np.nan)
    ks = np.array(sorted(track["box"]))
    B = np.array([track["box"][k] for k in ks])
    gap = max(every, int(max_gap_s * fps))
    for t in range(ks[0], ks[-1] + 1):
        j = int(np.searchsorted(ks, t))
        if ks[j] == t:
            out[t] = B[j]
            continue
        a, b = ks[j - 1], ks[j]
        if b - a > gap:
            continue
        w = (t - a) / (b - a)
        out[t] = B[j - 1] * (1 - w) + B[j] * w
    return out


def _moving_mean(x, k):
    k = max(1, int(k) | 1)
    pad = np.pad(x, (k // 2, k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def crop_boxes(tr: np.ndarray, fps: float) -> tuple[slice, np.ndarray]:
    """Сглаженные квадраты (cx, cy, сторона) на отрезке от первой до последней рамки."""
    ok = ~np.isnan(tr[:, 0])
    if ok.sum() < 3:
        raise ValueError("корова не найдена")
    i0, i1 = int(np.argmax(ok)), len(ok) - int(np.argmax(ok[::-1]))
    tr = tr[i0:i1, :4]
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


def box_to_crop(box, cx, cy, side) -> np.ndarray:
    """Рамка кадра x0, y0, x1, y1 -> xywh в координатах обрезки 640×640."""
    s = CROP / side
    x0, y0 = (box[0] - cx) * s + CROP / 2, (box[1] - cy) * s + CROP / 2
    return np.array([x0, y0, (box[2] - box[0]) * s, (box[3] - box[1]) * s])


# ---------- DeepLabCut SuperAnimal-Quadruped (только HRNet) ----------

class SuperAnimal:
    def __init__(self, batch_size=16, device="cpu"):
        from deeplabcut.pose_estimation_pytorch.apis.utils import get_pose_inference_runner
        from deeplabcut.pose_estimation_pytorch.config.pose import PoseConfig
        from deeplabcut.pose_estimation_pytorch.modelzoo.utils import get_super_animal_snapshot_path

        sa, model = "superanimal_quadruped", "hrnet_w32"
        # detector_name нужен только чтобы конфигурация была top-down (без него — bottom-up по всему
        # кадру: в 6 раз медленнее и хуже); сам Faster R-CNN не загружается, рамки даёт YOLO
        cfg = PoseConfig.build_for_superanimal_inference(sa, model_name=model, detector_name="fasterrcnn_resnet50_fpn_v2",
                                                          max_individuals=1, device=device)
        assert str(cfg["method"]).endswith("TOP_DOWN")
        assert list(cfg["metadata"]["bodyparts"]) == KP39
        self.pose = get_pose_inference_runner(cfg, snapshot_path=get_super_animal_snapshot_path(sa, model),
                                              batch_size=batch_size, max_individuals=1)

    def __call__(self, rgb: list[np.ndarray], boxes: list[np.ndarray | None]) -> np.ndarray:
        """Кадры 640×640 RGB и рамки xywh (None — коровы нет) -> (T, 39, 3); пропуск = −1."""
        out = np.full((len(rgb), len(KP39), 3), -1.0)
        idx = [t for t, b in enumerate(boxes) if b is not None]
        if not idx:
            return out
        ctx = [{"bboxes": boxes[t][None].astype(np.float32), "bbox_scores": np.ones(1, np.float32)} for t in idx]
        preds = self.pose.inference(images=[(rgb[t], c) for t, c in zip(idx, ctx)])
        for t, p in zip(idx, preds):
            bp = p.get("bodyparts")
            if bp is not None and len(bp):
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
        self.cnn = ort.InferenceSession(str(CNN_PATH), _ort_options(), providers=["CPUExecutionProvider"])
        self.threshold = float(self.w["threshold"])
        assert abs(self.threshold - S.THRESHOLD) < 1e-9, "порог шкалы не совпадает с моделью"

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
    """Позы при 30 к/с -> вероятность, причины отказа (код) и диагностика."""
    res = {"answered": False, "probability": None, "threshold": ens.threshold, "p_logistic": None, "p_cnn": None,
           "n_windows": 0, "refusal": None}
    n = normalize(a30)
    if n is None:
        res["refusal"] = "no_cow"
        return res
    res["body_length_px"] = n["bl"]
    res["direction"] = "left_to_right" if n["dir"] > 0 else "right_to_left"
    res["mirrored"] = n["dir"] < 0
    res["lateral_view_index"] = lateral_index(n)
    seq, feat = _seq_one(a30), _feat_one(a30, LMIN)
    if feat is not None:
        res["features"] = feat
        res["p_logistic"] = ens.p_lr(feat)
    if seq is not None:
        res["p_cnn"], res["n_windows"] = ens.p_cnn(seq)
    li = res["lateral_view_index"]
    if not (np.isfinite(li) and li >= 0.8):
        res["refusal"] = "not_side"
    if res["p_logistic"] is None or res["p_cnn"] is None:
        res["refusal"] = res["refusal"] or ("too_short" if seq is None or len(n["pos"]) < 64 else "no_gait")
        return res
    res["probability"] = (res["p_logistic"] + res["p_cnn"]) / 2
    return res


# ---------- весь конвейер ----------

class Pipeline:
    def __init__(self, fps: float = ANALYSIS_FPS):
        self.fps = fps
        self.every = max(1, round(YOLO_EVERY * fps / ANALYSIS_FPS))   # YOLO всегда ~5 раз в секунду
        self.yolo = CowDetector()
        self.sa = SuperAnimal()
        self.ens = Ensemble()
        self.norms = json.loads(NORMS.read_text(encoding="utf-8"))

    def __call__(self, path: str | Path, progress=lambda stage, frac: None, keep: dict | None = None) -> dict:
        t0 = time.perf_counter()
        tm = {}
        frames, times, vinfo = read_video(path, self.fps)
        T = len(frames)
        tm["read_s"] = time.perf_counter() - t0
        progress("Ищу корову…", 0.05)
        t1 = time.perf_counter()
        boxes = []
        for i, f in enumerate(frames):
            boxes.append(self.yolo(f) if i % self.every == 0 or i == T - 1 else None)
        n_yolo = sum(b is not None for b in boxes)
        tracks = build_tracks(boxes, max_gap=int(self.fps))
        track, tinfo = choose_track(tracks, n_yolo)
        tm["yolo_s"] = time.perf_counter() - t1
        base = {"video": vinfo, "tracks": tinfo, "frames_analysis": T, "duration_s": vinfo["duration_s"],
                "model": self.ens.w["experiment"],
                "pose": "DeepLabCut 3.0.2 SuperAnimal-Quadruped HRNet-W32 на рамке YOLOv8, 39 точек"}
        if track is None or len(track["box"]) < 3:
            tm["total_s"] = time.perf_counter() - t0
            return S.summarize({**base, "refusal": "no_cow", "probability": None, "timings": tm, "quality": 0}, self.norms)
        tr = track_boxes(track, T, self.every, fps=self.fps)
        sl, sq = crop_boxes(tr, self.fps)
        progress("Ставлю точки…", 0.2)
        t1 = time.perf_counter()
        rgb, cboxes = [], []
        for t, (cx, cy, side) in zip(range(sl.start, sl.stop), sq):
            rgb.append(np.ascontiguousarray(crop_frame(frames[t], cx, cy, side)[..., ::-1]))
            cboxes.append(None if np.isnan(tr[t, 0]) else box_to_crop(tr[t], cx, cy, side))
        tm["crop_s"] = time.perf_counter() - t1
        t1 = time.perf_counter()
        raw = self.sa(rgb, cboxes)
        tm["pose_s"] = time.perf_counter() - t1
        progress("Считаю походку…", 0.9)
        t1 = time.perf_counter()
        a = to_pose(raw)
        a30 = resample(a, self.fps, FPS).astype(np.float32)
        res = score_pose(a30, self.ens)
        tm["model_s"] = time.perf_counter() - t1
        # точки в координатах кадра для отрисовки скелета
        scale = sq[:, 2:3] / CROP
        fx = sq[:, 0:1] + (raw[..., 0] - CROP / 2) * scale
        fy = sq[:, 1:2] + (raw[..., 1] - CROP / 2) * scale
        miss = raw[..., 2] <= 0
        fx[miss], fy[miss] = -1, -1
        pose_frames = [[round(float(times[sl.start + i]), 3),
                        [[round(float(fx[i, k]), 1), round(float(fy[i, k]), 1), round(float(raw[i, k, 2]), 2)] for k in range(len(KP39))]]
                       for i in range(len(sq))]
        found = float(np.mean((a[:, I18, 2] > 0.5).sum(1) >= 9))
        lik = float(np.mean(a[:, I18, 2]))
        reg = (res.get("features") or {}).get("stride_regularity", 0.0)
        q, qparts = S.quality(found, lik, res.get("lateral_view_index", float("nan")), len(sq) / self.fps, reg)
        tm["total_s"] = time.perf_counter() - t0
        res.update(base, quality=q, quality_parts=qparts, walking_s=len(sq) / self.fps, pose_found=found,
                   mean_likelihood=lik, timings=tm,
                   skeleton={"keypoints": KP39, "frames": pose_frames, "width": int(frames[0].shape[1]),
                             "height": int(frames[0].shape[0])})
        if keep is not None:
            keep.update(raw=raw, crop=sq, crop_start=sl.start, times=times)
        return S.summarize(res, self.norms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--out", default=str(ROOT / ".local" / "server_runs"))
    ap.add_argument("--fps", type=float, default=ANALYSIS_FPS, help="частота анализа поз (по умолчанию 15)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    pipe = Pipeline(a.fps)
    print(f"модели загружены за {time.perf_counter() - t:.1f} с")
    for v in a.videos:
        keep = {}
        try:
            r = pipe(v, keep=keep)
        except Exception as e:                      # одно плохое видео не останавливает прогон
            r = {"error": f"{type(e).__name__}: {e}"}
        r["file"] = str(v)
        stem = Path(v).stem
        sk = r.pop("skeleton", None)
        (out / f"{stem}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
        if keep:
            np.savez_compressed(out / f"{stem}.npz", raw=keep["raw"], crop=keep["crop"], crop_start=keep["crop_start"],
                                times=keep["times"], skeleton=json.dumps(sk))
        print(f"{stem}: балл={r.get('score')} p={r.get('probability') and round(r['probability'], 3)} "
              f"качество={r.get('quality')} отказ={r.get('refusal')} время {r.get('timings', {}).get('total_s', 0):.1f} с")


if __name__ == "__main__":
    main()
