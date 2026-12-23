"""ניתוח טכני מקומי (בלי עלות API): לכל חצי שנייה בכל קליפ -
עוצמת שמע, כמות תנועה, חדות ובהירות. התוצאות נשמרות במטמון ולא מחושבות פעמיים.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from media import Clip, audio_mono, gray_frames

STEP = 0.5  # שניות בין מדידות


def _sharpness(img: np.ndarray) -> float:
    """שונות של הלפלסיאן: גבוה = חד, נמוך = מטושטש."""
    f = img.astype(np.float32)
    lap = -4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]
    return float(lap.var())


def compute(clip: Clip, cache_dir: Path) -> dict[str, np.ndarray]:
    cache = cache_dir / f"{clip.path.stem}.signals.npz"
    if cache.exists():
        return dict(np.load(cache))

    motion, sharp, bright = [], [], []
    prev = None
    for fr in gray_frames(clip.path, fps=1 / STEP):
        sharp.append(_sharpness(fr))
        bright.append(float(fr.mean()))
        motion.append(0.0 if prev is None else float(np.abs(fr.astype(np.int16) - prev).mean()))
        prev = fr.astype(np.int16)
    n = len(sharp)

    rms = np.full(n, -90.0)
    if clip.has_audio:
        a = audio_mono(clip.path)
        hop = int(8000 * STEP)
        for i in range(min(n, len(a) // hop)):
            seg = a[i * hop:(i + 1) * hop]
            rms[i] = 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9)

    out = {
        "t": np.arange(n) * STEP,
        "audio_db": rms,
        "motion": np.array(motion),
        "sharpness": np.array(sharp),
        "brightness": np.array(bright),
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **out)
    return out
