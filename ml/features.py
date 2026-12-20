"""Понятные признаки походки по 39 точкам SuperAnimal-Quadruped (клип при 30 к/с).

Все расстояния — в длинах тела (медиана neck_base→tail_base), время — в секундах,
поэтому признаки не зависят от расстояния до камеры и разрешения.
Кадр обрезки Zenodo следует за коровой, поэтому настоящей скорости по земле нет:
скорость оценивается через шаг (ход копыта относительно тела / доля опоры / период).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks, savgol_filter

from .data import FPS, IDX, interp_nan, normalize

FRONT = {"left": IDX["front_left_paw"], "right": IDX["front_right_paw"]}
HIND = {"left": IDX["back_left_paw"], "right": IDX["back_right_paw"]}


def _smooth(x, w=7):
    return savgol_filter(x, w, 2, axis=0) if len(x) > w else x


def _amp(x):
    return float(np.percentile(x, 95) - np.percentile(x, 5))


def _highpass(x, sec=1.0):
    """Убрать медленный дрейф скользящим средним ~sec секунд."""
    k = max(3, int(round(sec * FPS)) | 1)
    pad = np.pad(x, (k // 2, k // 2), mode="edge")
    return x - np.convolve(pad, np.ones(k) / k, mode="valid")


def _acf(x):
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    return ac / (ac[0] + 1e-12)


def stride_period(sig, lo=0.6, hi=2.2):
    """Период шага (с) и регулярность по средней автокорреляции ходов копыт."""
    ac = np.mean([_acf(s) for s in sig], 0)
    a, b = int(lo * FPS), min(int(hi * FPS), len(ac) - 1)
    if b <= a + 2:
        return np.nan, np.nan
    seg = ac[a:b]
    pk, _ = find_peaks(seg)
    k = pk[np.argmax(seg[pk])] if len(pk) else int(np.argmax(seg))
    return (a + k) / FPS, float(seg[k])


def _xcorr_phase(a, b, period):
    """Сдвиг фазы b относительно a в долях периода (0..1)."""
    n = len(a)
    P = int(round(period * FPS))
    a, b = a - a.mean(), b - b.mean()
    best, lag = -np.inf, 0
    for L in range(P):
        c = np.dot(a[:n - L], b[L:]) / (n - L)
        if c > best:
            best, lag = c, L
    return lag / P


FEATURES = [
    # спина
    "arch_mean", "arch_sd", "arch_range", "back_tilt_deg", "back_tilt_sd",
    # голова
    "head_height", "head_bob_amp", "head_bob_sd", "withers_bob_amp", "head_bob_to_withers",
    # шаг
    "stride_period_s", "stride_regularity", "front_stride_len", "hind_stride_len",
    "front_lift", "hind_lift", "duty_front", "duty_hind",
    # асимметрия
    "asym_front_len", "asym_hind_len", "asym_front_lift", "asym_hind_lift",
    "asym_front_duty", "asym_hind_duty", "phase_dev_front", "phase_dev_hind",
    # следы задних и передних копыт
    "tracking_up", "hind_reach",
    # скорость и плавность
    "speed_bl_s", "cadence_hz", "jerk_paws", "jerk_back",
    # суставы и посадка головы
    "knee_rom_front", "knee_rom_hind", "asym_knee_rom_front", "asym_knee_rom_hind",
    "knee_angle_front", "knee_angle_hind", "head_angle_deg", "head_angle_sd", "head_forward",
    # постановка ног
    "arch_p90", "knee_angle_hind_p5", "asym_knee_angle_front", "asym_knee_angle_hind",
    "leg_angle_front", "leg_angle_hind", "hind_under", "front_under",
]
FEAT_VERSION = 3


def gait_features(n) -> dict | None:
    """Признаки одного нормализованного клипа (вывод data.normalize)."""
    pos = interp_nan(n["pos"])
    T = len(pos)
    if T < 64:
        return None
    pos = _smooth(pos)
    x, y = pos[..., 0], -pos[..., 1]          # y вверх
    nb, tb, bm = IDX["neck_base"], IDX["tail_base"], IDX["back_middle"]
    f = {}

    # --- изгиб спины: высота back_base/middle/end над линией neck_base→tail_base
    dx = x[:, tb] - x[:, nb]
    dx = np.where(np.abs(dx) < 0.2, -0.2, dx)   # защита от вида спереди
    mids = [IDX["back_base"], bm, IDX["back_end"]]
    # высота точки спины над прямой neck_base→tail_base в той же x (y вверх): >0 — спина выгнута
    arch = np.mean([y[:, k] - (y[:, nb] + (y[:, tb] - y[:, nb]) * (x[:, k] - x[:, nb]) / dx) for k in mids], 0)
    f["arch_mean"] = float(np.mean(arch))
    f["arch_sd"] = float(np.std(arch))
    f["arch_range"] = _amp(arch)
    # >0: холка выше хвоста; |dx| — чтобы ошибка позы не давала скачок угла на 180°
    tilt = np.degrees(np.arctan2(y[:, nb] - y[:, tb], np.abs(x[:, nb] - x[:, tb]) + 1e-6))
    f["back_tilt_deg"] = float(np.median(tilt))
    f["back_tilt_sd"] = float(np.std(tilt))

    # --- голова: высота носа относительно холки и вертикальные кивки
    nose = IDX["nose"]
    f["head_height"] = float(np.median(y[:, nose] - y[:, nb]))
    hb = _highpass(y[:, nose])
    wb = _highpass(y[:, nb])
    f["head_bob_amp"] = _amp(hb)
    f["head_bob_sd"] = float(np.std(np.diff(hb)) * FPS)
    f["withers_bob_amp"] = _amp(wb)
    f["head_bob_to_withers"] = f["head_bob_amp"] / (f["withers_bob_amp"] + 0.01)

    # --- копыта относительно тела
    def paw(k):
        return x[:, k] - x[:, [nb, tb]].mean(1), y[:, k] - y[:, [nb, tb]].mean(1)
    sig = {}
    for side in ("left", "right"):
        sig["F" + side] = paw(FRONT[side])
        sig["H" + side] = paw(HIND[side])
    hx = {k: _highpass(v[0], 2.5) for k, v in sig.items()}
    period, reg = stride_period([hx[k] for k in hx])
    if not np.isfinite(period):
        return None
    f["stride_period_s"] = period
    f["stride_regularity"] = reg
    f["cadence_hz"] = 1.0 / period

    stride, lift, duty = {}, {}, {}
    for k, (px, py) in sig.items():
        stride[k] = _amp(hx[k])
        lift[k] = _amp(_highpass(py, 2.5))
        v = np.gradient(_smooth(px, 9))
        duty[k] = float(np.mean(v < 0))       # в опоре копыто едет назад относительно тела
    f["front_stride_len"] = (stride["Fleft"] + stride["Fright"]) / 2
    f["hind_stride_len"] = (stride["Hleft"] + stride["Hright"]) / 2
    f["front_lift"] = (lift["Fleft"] + lift["Fright"]) / 2
    f["hind_lift"] = (lift["Hleft"] + lift["Hright"]) / 2
    f["duty_front"] = (duty["Fleft"] + duty["Fright"]) / 2
    f["duty_hind"] = (duty["Hleft"] + duty["Hright"]) / 2

    def asym(d, a, b):
        return abs(d[a] - d[b]) / (abs(d[a]) + abs(d[b]) + 1e-6)
    f["asym_front_len"] = asym(stride, "Fleft", "Fright")
    f["asym_hind_len"] = asym(stride, "Hleft", "Hright")
    f["asym_front_lift"] = asym(lift, "Fleft", "Fright")
    f["asym_hind_lift"] = asym(lift, "Hleft", "Hright")
    f["asym_front_duty"] = abs(duty["Fleft"] - duty["Fright"])
    f["asym_hind_duty"] = abs(duty["Hleft"] - duty["Hright"])
    # у здоровой коровы левая и правая нога сдвинуты на полпериода
    f["phase_dev_front"] = abs(_xcorr_phase(hx["Fleft"], hx["Fright"], period) - 0.5)
    f["phase_dev_hind"] = abs(_xcorr_phase(hx["Hleft"], hx["Hright"], period) - 0.5)

    # --- скорость по шагу: ход копыта в опоре = скорость × время опоры
    duty_all = np.clip(np.mean(list(duty.values())), 0.3, 0.9)
    speed = np.mean(list(stride.values())) / (duty_all * period)
    f["speed_bl_s"] = float(speed)

    # --- tracking up: куда ставится заднее копыто относительно следа переднего той же стороны.
    # След переднего — его положение при отрыве (минимум x относительно тела); к моменту
    # постановки заднего (максимум x) тело ушло вперёд на speed*dt, след сместился назад.
    tu, reach = [], []
    dist = max(3, int(0.6 * period * FPS))
    for side in ("left", "right"):
        fx, hxs = sig["F" + side][0], sig["H" + side][0]
        lo, _ = find_peaks(-fx, distance=dist)
        td, _ = find_peaks(hxs, distance=dist)
        for t in td:
            prev = lo[(lo < t) & (lo >= t - int(period * FPS))]
            if len(prev):
                t0 = prev[-1]
                tu.append(hxs[t] - (fx[t0] - speed * (t - t0) / FPS))
                reach.append(hxs[t] - fx[t0])
    f["tracking_up"] = float(np.median(tu)) if tu else np.nan
    f["hind_reach"] = float(np.median(reach)) if reach else np.nan

    # --- плавность: нормированный рывок
    def jerk(s, scale):
        d3 = np.diff(s, 3) * FPS ** 3
        return float(np.sqrt(np.mean(d3 ** 2)) / (scale + 1e-3))
    f["jerk_paws"] = float(np.mean([jerk(hx[k], stride[k] * (2 * np.pi / period) ** 3) for k in hx]))
    f["jerk_back"] = jerk(y[:, bm] - y[:, [nb, tb]].mean(1), 1.0) / 100

    # --- сгибание колен: угол бедро–колено–копыто, размах (p95−p5) и среднее
    def angle(a, b, c):
        v1 = np.stack([x[:, a] - x[:, b], y[:, a] - y[:, b]], 1)
        v2 = np.stack([x[:, c] - x[:, b], y[:, c] - y[:, b]], 1)
        cos = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-6)
        return np.degrees(np.arccos(np.clip(cos, -1, 1)))
    rom, ang = {}, {}
    for leg in ("front", "back"):
        for side in ("left", "right"):
            k = f"{leg}_{side}"
            a = angle(IDX[k + "_thai"], IDX[k + "_knee"], IDX[k + "_paw"])
            rom[k], ang[k] = _amp(a), float(np.median(a))
    f["knee_rom_front"] = (rom["front_left"] + rom["front_right"]) / 2
    f["knee_rom_hind"] = (rom["back_left"] + rom["back_right"]) / 2
    f["asym_knee_rom_front"] = asym(rom, "front_left", "front_right")
    f["asym_knee_rom_hind"] = asym(rom, "back_left", "back_right")
    f["knee_angle_front"] = (ang["front_left"] + ang["front_right"]) / 2
    f["knee_angle_hind"] = (ang["back_left"] + ang["back_right"]) / 2
    # голова: наклон линии холка→нос (<0 — опущена) и вынос вперёд
    ha = np.degrees(np.arctan2(y[:, nose] - y[:, nb], np.abs(x[:, nose] - x[:, nb]) + 1e-6))
    f["head_angle_deg"] = float(np.median(ha))
    f["head_angle_sd"] = float(np.std(_highpass(ha)))
    f["head_forward"] = float(np.median(x[:, nose] - x[:, nb]))

    # --- постановка ног
    f["arch_p90"] = float(np.percentile(arch, 90))
    hk = [angle(IDX[f"back_{sd}_thai"], IDX[f"back_{sd}_knee"], IDX[f"back_{sd}_paw"]) for sd in ("left", "right")]
    f["knee_angle_hind_p5"] = float(np.mean([np.percentile(a, 5) for a in hk]))
    f["asym_knee_angle_front"] = abs(ang["front_left"] - ang["front_right"])
    f["asym_knee_angle_hind"] = abs(ang["back_left"] - ang["back_right"])

    def leg_angle(leg):   # наклон бедро→копыто от вертикали, >0 — копыто впереди бедра
        return float(np.mean([np.median(np.degrees(np.arctan2(
            x[:, IDX[f"{leg}_{sd}_paw"]] - x[:, IDX[f"{leg}_{sd}_thai"]],
            y[:, IDX[f"{leg}_{sd}_thai"]] - y[:, IDX[f"{leg}_{sd}_paw"]] + 1e-6))) for sd in ("left", "right")]))
    f["leg_angle_front"] = leg_angle("front")
    f["leg_angle_hind"] = leg_angle("back")
    # насколько копыта подведены под корпус (по x, в длинах тела)
    f["hind_under"] = float(np.median((x[:, HIND["left"]] + x[:, HIND["right"]]) / 2 - x[:, tb]))
    f["front_under"] = float(np.median((x[:, FRONT["left"]] + x[:, FRONT["right"]]) / 2 - x[:, nb]))
    return {k: float(f[k]) for k in FEATURES}


def clip_features(a, lmin: float = 0.2) -> dict | None:
    n = normalize(a, lmin=lmin)
    return None if n is None else gait_features(n)
