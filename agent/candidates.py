"""איחוד הניתוח הטכני והוויזואלי לרשימת "רגעים מועמדים" לסרטון.

- דובר: חלונות של 6-12 שניות שבהם הדובר נלהב (שמע חזק, תנועות ידיים, דירוג הבעה גבוה).
  גבולות החלון נקבעים בהפסקות דיבור, כדי לא לחתוך באמצע מילה.
- קהל/אווירה: חלונות של 3-6 שניות יציבים ואיכותיים.
לכל רגע נשמרת גם "שעת הקיר" (לפי שעת תחילת הצילום), כדי לסנכרן בין מצלמות.
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np

from media import Clip
from signals import STEP

SPEAKER_SHOTS = {"speaker_closeup", "speaker_wide"}
CROWD_SHOTS = {"crowd_wide", "crowd_close", "venue_detail"}
AUDIENCE_SHOTS = {"crowd_wide", "crowd_close"}  # רק אלה נכנסים כ"צילום קהל" - לא במה ריקה ולא אדם ליד המיקרופון


def _z(x: np.ndarray) -> np.ndarray:
    s = x.std()
    return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)


def _smooth(x: np.ndarray, sec: float) -> np.ndarray:
    k = max(1, int(sec / STEP))
    return np.convolve(x, np.ones(k) / k, mode="same")


def _vision_on_grid(vision: list[dict], t: np.ndarray, key: str) -> np.ndarray:
    """מפזר דירוגי פריימים בודדים על ציר של חצי שנייה (הדירוג הקרוב ביותר)."""
    vt = np.array([v["t"] for v in vision])
    vals = np.array([float(v[key]) for v in vision])
    idx = np.abs(t[:, None] - vt[None, :]).argmin(axis=1)
    return vals[idx]


def _nearest_vision(vision: list[dict], t: float) -> dict:
    return min(vision, key=lambda v: abs(v["t"] - t))


def classify(vision: list[dict]) -> str:
    shots = [v["shot"] for v in vision if v["usable"]]
    if not shots:
        return "unusable"
    speaker = sum(s in SPEAKER_SHOTS for s in shots)
    if speaker >= len(shots) / 2:
        return "speaker"
    # "קהל" רק אם באמת רואים בו קהל (קליפ של במה ריקה / מנחה ליד המיקרופון - לא)
    audience = sum(s in AUDIENCE_SHOTS for s in shots)
    return "crowd" if audience >= max(3, len(shots) * 0.25) else "other"


def _wall(clip: Clip, t: float) -> str | None:
    return (clip.started_at + timedelta(seconds=t)).isoformat() if clip.started_at else None


def speaker_moments(clip: Clip, sig: dict, vision: list[dict], max_n: int = 12) -> list[dict]:
    t = sig["t"]
    audio = sig["audio_db"]
    score = (
        0.35 * _z(_smooth(audio, 4))
        + 0.25 * _z(_smooth(sig["motion"], 3))          # תנועות ידיים
        + 0.25 * _z(_vision_on_grid(vision, t, "expressiveness"))
        + 0.15 * _z(_vision_on_grid(vision, t, "quality"))
    )
    score = _smooth(score, 6)
    pause_level = np.percentile(audio, 25)
    taken = np.zeros(len(t), bool)
    out = []
    for i in np.argsort(-score):
        if len(out) >= max_n:
            break
        if taken[max(0, i - int(30 / STEP)): i + int(30 / STEP)].any():
            continue  # לפחות 30 שניות בין רגעים, כדי לגוון
        if not _nearest_vision(vision, t[i])["usable"]:
            continue
        start, end = _snap_to_pauses(audio, i, pause_level)
        taken[i] = True
        v = _nearest_vision(vision, t[i])
        out.append({
            "clip": clip.name, "kind": "speaker", "start": round(t[start], 2), "end": round(t[end], 2),
            "score": round(float(score[i]), 3), "wall_time": _wall(clip, t[start]), "note": v["note"],
        })
    return sorted(out, key=lambda m: m["start"])


def _snap_to_pauses(audio: np.ndarray, center: int, pause_level: float, min_s=6, max_s=12) -> tuple[int, int]:
    """מרחיב חלון סביב center עד הפסקות דיבור, באורך 6-12 שניות."""
    n = len(audio)
    half_min, half_max = int(min_s / 2 / STEP), int(max_s / 2 / STEP)
    start = max(0, center - half_min)
    for j in range(center - half_min, max(-1, center - half_max), -1):
        if j >= 0 and audio[j] <= pause_level:
            start = j
            break
    end = min(n - 1, center + half_min)
    for j in range(center + half_min, min(n, center + half_max)):
        if audio[j] <= pause_level:
            end = j
            break
    return start, end


def crowd_moments(clip: Clip, sig: dict, vision: list[dict], max_n: int = 8) -> list[dict]:
    t = sig["t"]
    win = int(4 / STEP)
    if len(t) < 2:
        return []
    quality = _vision_on_grid(vision, t, "quality")
    usable = _vision_on_grid(vision, t, "usable")
    # רעידות = תנועה לא אחידה; תנועת מצלמה חלקה (פאן) זה בסדר
    jitter = np.abs(np.diff(sig["motion"], prepend=sig["motion"][0]))
    score = _smooth(quality, 3) - 0.5 * _z(_smooth(jitter, 2)) + 0.3 * _z(_smooth(sig["sharpness"], 2))
    score[usable < 0.5] = -99
    # רק רגעים שבהם כל הפריימים שנבדקו (בחלון של הרגע ובקרבתו) מראים קהל. לעולם לא דובר או אדם
    # אחר ליד המיקרופון - צילום קהל עלול להופיע בזמן שרב מדבר, ואסור שיופיע שם אדם אחר
    vt = np.array([v["t"] for v in vision])
    aud = np.array([v["shot"] in AUDIENCE_SHOTS and v["usable"] for v in vision])
    for i in range(len(t)):
        near = np.abs(vt - t[i]) <= 4.0
        if not near.any():
            near = np.abs(vt - t[i]) == np.abs(vt - t[i]).min()
        if not aud[near].all():
            score[i] = -99
    taken = np.zeros(len(t), bool)
    out = []
    for i in np.argsort(-score):
        if len(out) >= max_n or score[i] < -50:
            break
        s, e = max(0, i - win // 2), min(len(t) - 1, i + win // 2)
        if taken[s:e + 1].any():
            continue
        taken[s:e + 1] = True
        out.append({
            "clip": clip.name, "kind": "crowd", "start": round(t[s], 2), "end": round(t[e] + STEP, 2),
            "score": round(float(score[i]), 3), "wall_time": _wall(clip, t[s]),
            "note": _nearest_vision(vision, t[i])["note"],
        })
    return sorted(out, key=lambda m: m["start"])
