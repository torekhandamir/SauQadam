"""Готовые материалы для демо-сайта SauQadam (demo/) из прогона server.pipeline.

Для каждого ролика: исходное видео (H.264), видео со скелетом 39 точек (H.264, ≤10 МБ),
кадр-превью (JPEG) и JSON результата для страницы.

  .venv/Scripts/python.exe -m server.pipeline data/demo/*.mp4 --out .local/demo_runs
  .venv/Scripts/python.exe tools/demo_assets.py .local/demo_runs demo/assets "L (3)=lame-1" "N (2)=healthy-1" ...
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
MAX_W = 960
MAX_BYTES = 10 * 1024 * 1024

# цвета BGR: позвоночник — Electric Purple, левые ноги — Sand Beige, правые — светло-фиолетовый
PURPLE, SAND, LILAC, HEAD = (246, 92, 139), (196, 220, 232), (254, 181, 196), (210, 230, 240)
CHAINS = [
    (["nose", "upper_jaw"], HEAD), (["nose", "neck_end", "neck_base"], HEAD), (["throat_base", "throat_end"], HEAD),
    (["neck_base", "back_base", "back_middle", "back_end", "tail_base", "tail_end"], PURPLE),
    (["neck_base", "front_left_thai", "front_left_knee", "front_left_paw"], SAND),
    (["neck_base", "front_right_thai", "front_right_knee", "front_right_paw"], LILAC),
    (["tail_base", "back_left_thai", "back_left_knee", "back_left_paw"], SAND),
    (["tail_base", "back_right_thai", "back_right_knee", "back_right_paw"], LILAC),
]


def draw(img, P, idx, sx, sy):
    r = max(2, int(round(img.shape[1] / 200)))
    ok = lambda p: p[2] >= 0.3 and p[0] >= 0
    pt = lambda p: (int(round(p[0] * sx * 16)), int(round(p[1] * sy * 16)))     # shift=4: субпиксели
    for names, c in CHAINS:
        for a, b in zip(names, names[1:]):
            pa, pb = P[idx[a]], P[idx[b]]
            if ok(pa) and ok(pb):
                cv2.line(img, pt(pa), pt(pb), (20, 30, 20), r * 2 + 1, cv2.LINE_AA, 4)
                cv2.line(img, pt(pa), pt(pb), c, r, cv2.LINE_AA, 4)
    for p in P:
        if ok(p):
            cv2.circle(img, pt(p), int(r * 1.1 * 16), (20, 30, 20), -1, cv2.LINE_AA, 4)
            cv2.circle(img, pt(p), int(r * 0.75 * 16), (255, 255, 255) if p[2] > 0.6 else (190, 190, 190), -1, cv2.LINE_AA, 4)


def encode(frames_iter, w, h, fps, out: Path, crf: int):
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.3f}",
           "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p",
           "-profile:v", "high", "-movflags", "+faststart", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames_iter:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError(f"ffmpeg завершился с ошибкой: {out}")


def frames_of(path: Path, sk: dict | None, w: int, h: int):
    cap = cv2.VideoCapture(str(path))
    idx = {k: i for i, k in enumerate(sk["keypoints"])} if sk else None
    times = np.array([f[0] for f in sk["frames"]]) if sk else None
    i, fps = 0, cap.get(cv2.CAP_PROP_FPS) or 30
    while True:
        ok, f = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 or i / fps
        i += 1
        if (f.shape[1], f.shape[0]) != (w, h):
            f = cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)
        if sk:
            j = int(np.argmin(np.abs(times - t)))
            if abs(times[j] - t) <= 0.1:
                draw(f, sk["frames"][j][1], idx, w / sk["width"], h / sk["height"])
        yield f
    cap.release()


def build(run: Path, video: Path, out: Path, name: str) -> dict:
    r = json.loads((run / f"{video.stem}.json").read_text(encoding="utf-8"))
    sk = json.loads(str(np.load(run / f"{video.stem}.npz")["skeleton"]))
    cap = cv2.VideoCapture(str(video))
    W, H, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5) or 30
    cap.release()
    s = min(1.0, MAX_W / W)
    w, h = int(round(W * s / 2) * 2), int(round(H * s / 2) * 2)
    out.mkdir(parents=True, exist_ok=True)
    for crf in (22, 26, 30, 34):                      # подобрать сжатие под лимит 10 МБ
        encode(frames_of(video, sk, w, h), w, h, fps, out / f"{name}-skeleton.mp4", crf)
        encode(frames_of(video, None, w, h), w, h, fps, out / f"{name}.mp4", crf)
        if max((out / f"{name}-skeleton.mp4").stat().st_size, (out / f"{name}.mp4").stat().st_size) <= MAX_BYTES:
            break
    # превью: кадр, где точек больше всего (середина ходьбы)
    mid = sk["frames"][len(sk["frames"]) // 2][0]
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, mid * 1000)
    ok, f = cap.read()
    cap.release()
    f = cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out / f"{name}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 82])
    tm = r.get("timings", {})
    stages = [{"key": "find", "label": "Ищу корову", "seconds": round(tm.get("read_s", 0) + tm.get("yolo_s", 0), 2)},
              {"key": "pose", "label": "Ставлю 39 точек", "seconds": round(tm.get("crop_s", 0) + tm.get("pose_s", 0), 2)},
              {"key": "gait", "label": "Считаю походку", "seconds": round(tm.get("model_s", 0), 2)}]
    return {
        "id": name, "source_file": video.name,
        "label": {"L": "lame", "N": "healthy"}.get(video.stem[:1]), "duration_s": round(r["duration_s"], 2), "width": w, "height": h,
        "answered": r.get("answered", False), "score": r.get("score"), "level": r.get("level"),
        "level_text": r.get("level_text"), "verdict": r.get("verdict"), "confidence": r.get("confidence"),
        "quality": r.get("quality"), "probability": round(r["probability"], 3) if r.get("probability") is not None else None,
        "threshold": r.get("threshold"), "refusal": r.get("refusal"), "refusal_title": r.get("refusal_title"),
        "hint": r.get("hint"), "mirrored": r.get("mirrored"),
        "features": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.items()} for c in r.get("card", [])],
        "stages": stages, "total_s": round(tm.get("total_s", 0), 2), "model": r.get("model"), "pose": r.get("pose"),
        "video": f"assets/{name}.mp4", "skeleton_video": f"assets/{name}-skeleton.mp4", "poster": f"assets/{name}.jpg",
        "size_mb": round((out / f"{name}-skeleton.mp4").stat().st_size / 2**20, 2),
    }


def main():
    run, out, pairs = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    src = Path("data/demo")
    items = []
    for p in pairs:
        stem, name = p.split("=")
        items.append(build(run, src / f"{stem}.mp4", out, name))
        it = items[-1]
        print(f"{name}: балл {it['score']} ({it['level_text']}), качество {it['quality']}, скелет {it['size_mb']} МБ")
    (out / "results.json").write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    js = "window.SAUQADAM_DEMO=" + json.dumps(items, ensure_ascii=False) + ";\n"
    (out / "results.js").write_text(js, encoding="utf-8")


if __name__ == "__main__":
    main()
