"""Аугментации сырых поз (T, 39, 3) при 30 к/с, до нормализации.

- зеркало: x -> -x с заменой левых и правых точек. После нормализации направления это
  равносильно съёмке коровы с другого бока (левые и правые ноги меняются местами);
- сдвиг, масштаб и небольшой поворот кадра (наклон камеры);
- другая частота кадров: клип пересэмплируется к f ∈ [10, 30] к/с и обратно к 30 к/с;
- выпадение точек: точки с likelihood < 0,6 удаляются с вероятностью 0,3, любые — 2%;
- гауссов шум 0,5% длины тела.
"""
import numpy as np

from .data import SWAP39, FPS, resample


def augment(a: np.ndarray, rng: np.random.Generator, p_fps: float = 0.5) -> np.ndarray:
    a = a.copy()
    x, y = a[..., 0], a[..., 1]
    if rng.random() < 0.5:
        a = a[:, SWAP39]
        a[..., 0] = 640 - a[..., 0]
        x, y = a[..., 0], a[..., 1]
    # сдвиг, масштаб, поворот вокруг центра кадра
    s = np.exp(rng.uniform(np.log(0.75), np.log(1.33)))
    th = np.radians(rng.uniform(-5, 5))
    cx, cy = 320, 320
    xr = (x - cx) * np.cos(th) - (y - cy) * np.sin(th)
    yr = (x - cx) * np.sin(th) + (y - cy) * np.cos(th)
    a[..., 0] = cx + s * xr + rng.uniform(-60, 60)
    a[..., 1] = cy + s * yr + rng.uniform(-60, 60)
    # шум
    with np.errstate(all="ignore"):
        span = np.nanmedian(np.nanmax(a[..., 0], 1) - np.nanmin(a[..., 0], 1))
    span = span if np.isfinite(span) else 300.0
    a[..., :2] += rng.normal(0, 0.005 * span, a[..., :2].shape)
    # выпадение точек
    drop = ((a[..., 2] < 0.6) & (rng.random(a.shape[:2]) < 0.3)) | (rng.random(a.shape[:2]) < 0.02)
    a[drop, :2] = np.nan
    a[drop, 2] = 0
    # частота кадров
    if rng.random() < p_fps:
        f = rng.uniform(10, 30)
        a = resample(resample(a, FPS, f), f, FPS)
    return a.astype(np.float32)
