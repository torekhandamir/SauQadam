"""Загрузка поз Zenodo, приведение к 30 к/с, нормализация и окна для 1D-CNN.

Тестовые клипы этот модуль не отдаёт, пока явно не попросить split='test'
(это делает только ml/run_test.py после выбора модели).
"""
from __future__ import annotations

import hashlib
import io
import pickle
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ZEN = ROOT / "data" / "zenodo"
SPLITS = ROOT / "data" / "splits"
CACHE = ROOT / ".local" / "cache"
TEST_SHA256 = "3f60684d30e9e0e3cf54f5c38832b7487288977753d0059029cdec242bd63a5b"

FPS = 30.0
WIN, STRIDE = 64, 32
DATASETS = ("standard_cropping", "black_background")

# Порядок 39 точек SuperAnimal-Quadruped (= data/zenodo/keypoints.csv). Задан в коде, чтобы
# сервер (server/) работал без данных Zenodo; при наличии файла порядок сверяется.
KP39 = ['nose', 'upper_jaw', 'lower_jaw', 'mouth_end_right', 'mouth_end_left', 'right_eye', 'right_earbase',
        'right_earend', 'right_antler_base', 'right_antler_end', 'left_eye', 'left_earbase', 'left_earend',
        'left_antler_base', 'left_antler_end', 'neck_base', 'neck_end', 'throat_base', 'throat_end', 'back_base',
        'back_end', 'back_middle', 'tail_base', 'tail_end', 'front_left_thai', 'front_left_knee', 'front_left_paw',
        'front_right_thai', 'front_right_knee', 'front_right_paw', 'back_left_paw', 'back_left_thai',
        'back_right_thai', 'back_left_knee', 'back_right_knee', 'back_right_paw', 'belly_bottom',
        'body_middle_right', 'body_middle_left']
if (ZEN / "keypoints.csv").exists():
    assert pd.read_csv(ZEN / "keypoints.csv").keypoint.tolist() == KP39, "порядок точек Zenodo изменился"
IDX = {k: i for i, k in enumerate(KP39)}
SWAP39 = np.array([IDX[k.replace("left", "TMP").replace("right", "left").replace("TMP", "right")] for k in KP39])
# 18 точек статьи и порядок каналов .npz
KP18 = ['nose', 'neck_base', 'back_base', 'back_middle', 'back_end', 'tail_base',
        'front_left_thai', 'front_left_knee', 'front_left_paw', 'front_right_thai', 'front_right_knee', 'front_right_paw',
        'back_left_thai', 'back_left_knee', 'back_left_paw', 'back_right_thai', 'back_right_knee', 'back_right_paw']
I18 = np.array([IDX[k] for k in KP18])
BACK = np.array([IDX[k] for k in ['neck_base', 'back_base', 'back_middle', 'back_end', 'tail_base']])
PAWS = ['front_left_paw', 'front_right_paw', 'back_left_paw', 'back_right_paw']
# клипы VID_010 (240 к/с): видео из 4126 кадров целиком ушло в один клип каждого набора
FPS_OVERRIDE = {("standard_cropping", "lame/cow_0065"): 240.37,
                ("black_background", "lame/VID_010_cow_0001"): 240.37}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clip_table() -> pd.DataFrame:
    """Все клипы с меткой, группой, частью, 5 блоками CV и метаданными качества."""
    sp = pd.read_csv(SPLITS / "zenodo_clips.csv")
    cv5 = pd.read_csv(SPLITS / "zenodo_cv5.csv")
    sp = sp.merge(cv5[["video_group", "cv5"]].drop_duplicates(), on="video_group", how="left")
    meta = pd.concat([pd.read_csv(ZEN / f"clips_{d}.csv") for d in DATASETS])
    meta = meta[["dataset", "clip_id", "n_frames", "walking_direction", "lateral_view_index",
                 "usable_landmarks_mean"]]
    t = sp.merge(meta, on=["dataset", "clip_id"], how="left")
    fps = pd.read_csv(ZEN / "source_videos.csv").set_index("video_id").fps.to_dict()

    def clip_fps(r):
        if (r.dataset, r.clip_id) in FPS_OVERRIDE:
            return FPS_OVERRIDE[(r.dataset, r.clip_id)]
        cands = [c for c in str(r.video_candidates).split(";") if c in fps and fps[c] < 100]
        return float(np.mean([fps[c] for c in cands])) if cands else 30.0
    t["fps"] = t.apply(clip_fps, axis=1)
    t["y"] = (t.label == "lame").astype(int)
    t["lateral_ok"] = t.lateral_view_index >= 0.8
    t["key"] = t.dataset + ":" + t.clip_id
    return t.reset_index(drop=True)


def noisy_label_keys() -> set[str]:
    """Клипы из пар high/medium, где два прогона дали разные метки (шум разметки)."""
    m = pd.read_csv(ZEN / "matched_clip_pairs.csv")
    m = m[m.match_confidence.isin(["high", "medium"]) & ~m.labels_agree.astype(bool)]
    return set("black_background:" + m.black_background_clip_id) | set("standard_cropping:" + m.standard_cropping_clip_id)


def agreed_label_keys() -> set[str]:
    """Клипы, у которых метка подтверждена второй разметкой (пары high/medium с совпадением)."""
    m = pd.read_csv(ZEN / "matched_clip_pairs.csv")
    m = m[m.match_confidence.isin(["high", "medium"]) & m.labels_agree.astype(bool)]
    return set("black_background:" + m.black_background_clip_id) | set("standard_cropping:" + m.standard_cropping_clip_id)


# ---------- чтение и ресэмплинг ----------

def read_pose(df: pd.DataFrame) -> np.ndarray:
    """CSV DLC -> (T, 39, 3): x, y (NaN = пропуск), likelihood (0 = пропуск)."""
    a = np.stack([df[[f"{k}_x", f"{k}_y", f"{k}_likelihood"]].to_numpy(float) for k in KP39], 1)
    bad = (a[..., 2] <= 0) | (a[..., 0] < 0) | (a[..., 1] < 0)
    a[bad, :2] = np.nan
    a[bad, 2] = 0.0
    return a


def resample(a: np.ndarray, fps: float, target: float = FPS) -> np.ndarray:
    """Привести клип к частоте target. Пропуски не перекидываются через разрыв.

    При понижении частоты больше чем в 1,5 раза сначала усредняем по окну 1/target с,
    иначе — линейная интерполяция между соседними кадрами (оба должны быть видны).
    """
    T = len(a)
    if T == 0 or abs(fps - target) < 1e-6:
        return a.copy()
    dur = (T - 1) / fps
    n = int(np.floor(dur * target)) + 1
    tt = np.arange(n) / target * fps          # время в индексах исходных кадров
    out = np.full((n,) + a.shape[1:], np.nan)
    if fps > 1.5 * target:
        half = fps / target / 2
        for j, c in enumerate(tt):
            lo, hi = int(np.ceil(c - half)), int(np.floor(c + half))
            seg = a[max(lo, 0):min(hi, T - 1) + 1]
            with np.errstate(all="ignore"):
                out[j, :, :2] = np.nanmean(seg[..., :2], 0)
            out[j, :, 2] = seg[..., 2].mean(0)
    else:
        i0 = np.clip(np.floor(tt).astype(int), 0, T - 1)
        i1 = np.clip(i0 + 1, 0, T - 1)
        w = (tt - i0)[:, None, None]
        out = a[i0] * (1 - w) + a[i1] * w      # NaN в любом из соседей -> NaN
        exact = w[:, 0, 0] < 1e-9
        out[exact] = a[i0[exact]]
    out[np.isnan(out[..., 0]), 2] = 0.0
    out[np.isnan(out[..., 0]), :2] = np.nan
    return out


def load_clips(split: str = "train", table: pd.DataFrame | None = None) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """Клипы одной части (train или test) при 30 к/с. Кэш в .local/cache."""
    assert split in ("train", "test")
    if split == "test":
        assert sha256(SPLITS / "zenodo_test.csv") == TEST_SHA256, "замороженный тест изменён"
    t = clip_table() if table is None else table
    t = t[t.split == split].reset_index(drop=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    cf = CACHE / f"pose30_{split}.pkl"
    if cf.exists():
        d = pickle.loads(cf.read_bytes())
        if list(d) == t.key.tolist():
            return t, list(d.values())
    d = {}
    for ds in DATASETS:
        z = zipfile.ZipFile(ZEN / f"pose_{ds}.zip")
        for r in t[t.dataset == ds].itertuples():
            raw = read_pose(pd.read_csv(io.BytesIO(z.read(f"{ds}/{r.clip_id}.csv"))))
            d[r.key] = resample(raw, r.fps).astype(np.float32)
    d = {k: d[k] for k in t.key}
    cf.write_bytes(pickle.dumps(d))
    return t, list(d.values())


# ---------- нормализация (как prepare_sequences.py, но на numpy и после 30 к/с) ----------

def trim(a: np.ndarray) -> np.ndarray | None:
    """Убрать кадры без точек в начале и конце; None, если корова не найдена в >50% кадров."""
    det = ~np.isnan(a[:, I18, 0]).all(1)
    if not det.any():
        return None
    i0, i1 = det.argmax(), len(det) - det[::-1].argmax()
    a = a[i0:i1]
    if np.isnan(a[:, I18, 0]).all(1).mean() > 0.5:
        return None
    return a


def interp_nan(x: np.ndarray) -> np.ndarray:
    """Линейная интерполяция NaN по оси 0 для каждой колонки; края — ближайшим значением."""
    x = x.copy()
    flat = x.reshape(len(x), -1)
    t = np.arange(len(x))
    for j in range(flat.shape[1]):
        v = flat[:, j]
        ok = ~np.isnan(v)
        if ok.all():
            continue
        flat[:, j] = np.interp(t, t[ok], v[ok]) if ok.any() else 0.0
    return flat.reshape(x.shape)


def normalize(a: np.ndarray, lmin: float = 0.0):
    """(T,39,3) -> словарь: pos (T,39,2) в длинах тела, obs (T,39), bl, dir.

    Центр — среднее видимых спинных точек; масштаб — медиана neck_base→tail_base;
    клипы справа налево отражаются с заменой левых и правых точек.
    """
    a = trim(a)
    if a is None:
        return None
    a = a.copy()
    if lmin > 0:
        low = a[..., 2] < lmin
        a[low, :2] = np.nan
    x, y = a[..., 0], a[..., 1]
    obs = ~np.isnan(x)
    with np.errstate(all="ignore"):
        cx = np.nanmean(x[:, BACK], 1)
        cy = np.nanmean(y[:, BACK], 1)
    if np.isnan(cx).all():
        return None
    cx, cy = interp_nan(cx), interp_nan(cy)
    lik = a[..., 2]
    direction = 1
    if cx[-1] - cx[0] < 0:
        direction = -1
        x, cx = -x[:, SWAP39], -cx
        y, obs, lik = y[:, SWAP39], obs[:, SWAP39], lik[:, SWAP39]
    nb, tb = IDX["neck_base"], IDX["tail_base"]
    with np.errstate(all="ignore"):
        bl = np.nanmedian(np.hypot(x[:, nb] - x[:, tb], y[:, nb] - y[:, tb]))
        if not np.isfinite(bl) or bl < 1:
            bl = np.nanmedian(np.nanmax(x, 1) - np.nanmin(x, 1))
    if not np.isfinite(bl) or bl < 1:
        return None
    px = (x - cx[:, None]) / bl
    py = (y - cy[:, None]) / bl
    pos = np.stack([px, py], -1)
    return {"pos": pos, "obs": obs, "bl": float(bl), "dir": direction,
            "speed": np.diff(cx, prepend=cx[0]) / bl, "lik": lik}


def sequence_channels(n) -> np.ndarray:
    """91 канал статьи: x, y, vx, vy, маска по 18 точкам + скорость центра (в кадре обрезки)."""
    pos = interp_nan(n["pos"][:, I18])
    pos = np.nan_to_num(pos)
    v = np.diff(pos, axis=0, prepend=pos[:1])
    obs = n["obs"][:, I18].astype(np.float32)
    return np.concatenate([pos[..., 0], pos[..., 1], v[..., 0], v[..., 1], obs, n["speed"][:, None]], 1).astype(np.float32)


def windows(m: np.ndarray, win: int = WIN, stride: int = STRIDE) -> np.ndarray:
    if len(m) < win:
        return np.zeros((0, win, m.shape[1]), np.float32)
    return np.stack([m[i:i + win] for i in range(0, len(m) - win + 1, stride)])


def lateral_index(n) -> float:
    """Аналог lateral_view_index: |x шеи − x хвоста| / (копыта − спина) по вертикали, медианы."""
    p = n["pos"]
    nb, tb = IDX["neck_base"], IDX["tail_base"]
    paws = [IDX[k] for k in PAWS]
    with np.errstate(all="ignore"):
        horiz = np.nanmedian(np.abs(p[:, nb, 0] - p[:, tb, 0]))
        vert = np.nanmedian(np.nanmean(p[:, paws, 1], 1) - np.nanmean(p[:, BACK, 1], 1))
    return float(horiz / vert) if vert and np.isfinite(vert) and vert > 0 else float("nan")
