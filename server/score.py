"""Шкала хромоты 1–10, уровни, уверенность, качество видео 0–100 и подсказки при отказе.

Балл: вероятность ансамбля (0–1) кусочно-линейно переводится в 1–10 так, что порог шага 2
(0,44) приходится на границу 5/6: [0; 0,44) -> 1–5, [0,44; 1] -> 6–10. Пять ячеек по обе
стороны порога; бинарный ответ модели «хромает» начинается с 6. Уровни: 1–3 «Норма»,
4–6 «Посмотреть внимательнее» (зона вокруг порога, p 0,26–0,55), 7–10 «Вероятно хромает».
На предсказаниях CV шага 2 доля хромых по уровням 21% / 38% / 72% (server/norms.json).
"""
from __future__ import annotations

import math

THRESHOLD = 0.44
CUT = 5
LEVELS = {"normal": "Норма", "watch": "Посмотреть внимательнее", "lame": "Вероятно хромает"}
QUALITY_MIN = 40

# коды отказов -> что сказать и что переснять
HINTS = {
    "no_cow": ("Корова не найдена", "Снимите одну корову целиком, от носа до копыт, днём, без сильной тени и засветки."),
    "not_side": ("Ракурс не боковой", "Встаньте сбоку от прохода на 3–6 м, чтобы корова шла поперёк кадра, а не к камере или от неё."),
    "too_short": ("Слишком мало ходьбы", "Нужно 5–10 с ходьбы, хотя бы 2–3 полных шага. Начните запись до того, как корова войдёт в кадр."),
    "low_quality": ("Недостаточно данных", "Точки ног находятся неуверенно. Держите телефон неподвижно, снимайте днём, отправьте оригинальный файл без сжатия."),
    "no_gait": ("Шаг не найден", "Корова стоит или идёт неровно. Снимите, как она проходит кадр спокойным шагом."),
}


def to_score(p: float, thr: float = THRESHOLD) -> int:
    if p < thr:
        s = 1 + math.floor(CUT * p / thr)
        return int(min(max(s, 1), CUT))
    s = CUT + 1 + math.floor((10 - CUT) * (p - thr) / (1 - thr))
    return int(min(max(s, CUT + 1), 10))


def level(score: int) -> str:
    return "normal" if score <= 3 else "watch" if score <= 6 else "lame"


def confidence(p: float, thr: float = THRESHOLD) -> int:
    """0–100: насколько вероятность далека от порога (0 — ровно на пороге, 100 — p = 0 или 1)."""
    m = (p - thr) / (1 - thr) if p >= thr else (thr - p) / thr
    return int(round(100 * min(max(m, 0.0), 1.0)))


def _clip01(x):
    return 0.0 if not math.isfinite(x) else min(max(x, 0.0), 1.0)


def quality(found: float, likelihood: float, lateral: float, seconds: float, regularity: float) -> tuple[int, dict]:
    """Качество видео 0–100 из пяти частей (каждая 0–1):
    found — доля кадров с коровой; likelihood — средняя уверенность 18 точек модели;
    lateral — боковой индекс (0,8 -> 0, 1,1 и выше -> 1); seconds — длина ходьбы (2 с -> 0, 6 с -> 1);
    regularity — повторяемость шага по автокорреляции копыт (0 -> 0, 0,4 -> 1).
    """
    parts = {"found": _clip01(found), "likelihood": _clip01((likelihood - 0.3) / 0.4),
             "lateral": _clip01((lateral - 0.8) / 0.3), "length": _clip01((seconds - 2) / 4),
             "regularity": _clip01(regularity / 0.4)}
    w = {"found": 0.2, "likelihood": 0.25, "lateral": 0.25, "length": 0.15, "regularity": 0.15}
    return int(round(100 * sum(parts[k] * w[k] for k in w))), {k: round(v, 2) for k, v in parts.items()}


FEATURE_TEXT = {
    "knee_angle_hind": ("Скакательный сустав", "°", "Угол в задних суставах: у хромых меньше, ноги сильнее согнуты.", 1.0, 0),
    "arch_mean": ("Изгиб спины", "% длины тела", "Насколько середина спины выше линии холка–хвост: у хромых больше.", 100.0, 1),
    "head_height": ("Высота головы", "% длины тела", "Нос относительно холки (минус — ниже): у хромых голова ниже.", 100.0, 0),
}


def feature_card(feat: dict, norms: dict) -> list[dict]:
    """Три главных признака: значение, диапазон здоровых (p25–p75), медиана хромых и оценка."""
    out = []
    for k, (name, unit, note, mul, digits) in FEATURE_TEXT.items():
        n = norms["features"][k]
        v = feat.get(k)
        if v is None or not math.isfinite(v):
            continue
        lame_side = "below" if n["lame_median"] < n["healthy_median"] else "above"
        if n["healthy_p25"] <= v <= n["healthy_p75"]:
            status = "norm"
        elif (v < n["healthy_p25"]) == (lame_side == "below"):
            status = "lame_side" if (v < n["healthy_p10"] if lame_side == "below" else v > n["healthy_p90"]) else "edge"
        else:
            status = "other_side"
        out.append({"key": k, "name": name, "unit": unit, "note": note, "digits": digits, "value": v * mul,
                    "norm_lo": n["healthy_p25"] * mul, "norm_hi": n["healthy_p75"] * mul,
                    "norm_median": n["healthy_median"] * mul, "lame_median": n["lame_median"] * mul,
                    "status": status})
    return out


def summarize(res: dict, norms: dict) -> dict:
    """Добавить к ответу конвейера поля шкалы и карточки."""
    code = res.get("refusal")
    if code is None and res.get("probability") is not None and res.get("quality", 0) < QUALITY_MIN:
        code = "low_quality"
    if code:
        title, hint = HINTS[code]
        res.update(refusal=code, refusal_title=title, hint=hint, answered=False, score=None, level=None,
                   level_text=title, verdict=None)
    elif res.get("probability") is not None:
        p = res["probability"]
        s = to_score(p)
        res.update(answered=True, score=s, level=level(s), level_text=LEVELS[level(s)], confidence=confidence(p),
                   verdict="lame" if p >= THRESHOLD else "healthy")
    if res.get("features"):
        res["card"] = feature_card(res["features"], norms)
    return res
