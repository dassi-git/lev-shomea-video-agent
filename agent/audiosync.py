"""סנכרון הקלטות קול נפרדות (תיקיית audio, למשל מיקרופון אלחוטי על הדובר) עם הסרטונים.

הקלטה כזו נקייה בהרבה מהקול שהמצלמה קלטה מהרמקולים. הסוכן מוצא לבד איזו הקלטה שייכת לכל ציטוט:
1. לפי השעה (בשם הקובץ, או זמן הקובץ) - הערכה גסה.
2. לפי השוואת "גלי הקול" (מעטפת העוצמה) בין המצלמה להקלטה - מיקום מדויק עד כמה מאיות שנייה.
אם ההתאמה לא חד-משמעית - נשארים עם הקול של המצלמה (עדיף קול פחות נקי מאשר קול לא מסונכרן).
"""
from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

import media  # noqa: F401  (ffmpeg ב-PATH)
from media import probe

AUDIO_EXT = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".wma"}
ENV_RATE = 100        # נקודות מעטפת לשנייה (דיוק של 10 מילישניות)
COARSE_SEARCH = 180   # חיפוש ראשון: עד 3 דקות לכל כיוון מההערכה לפי השעה
FINE_SEARCH = 2.0     # חיפוש לכל ציטוט: עד 2 שניות סביב ההתאמה של הקליפ
MIN_PEAK = 6.0        # כמה חזקה ההתאמה צריכה להיות ביחס לרעש (בסטיות תקן)


def _clock(path: Path) -> datetime | None:
    """שעת תחילת ההקלטה מהשם (DJI_20261220220554 / DJI_03_20261220_220617 / 20261220-220617)."""
    m = re.search(r"(20\d{6})[_-]?(\d{6})", path.stem)
    if m:
        try:
            return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
        except ValueError:
            return None
    return None


def _duration(path: Path) -> float:
    """אורך קובץ קול (probe של media מיועד לסרטונים ונכשל על קובץ בלי תמונה)."""
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def _linked(recs: dict, a: str, b: str) -> bool:
    """האם שני קבצים הם חלקים רציפים של אותה הקלטה (בלי הפסקה ביניהם)."""
    def chain_of(f):
        seen = [f]
        while recs.get(seen[-1], {}).get("continues"):
            seen.append(recs[seen[-1]]["continues"])
        return seen
    return b in chain_of(a) or a in chain_of(b)


def _device(name: str) -> str:
    """שם המקליט בלי השעה: DJI_03_20261220_220617.WAV -> dji_03__.wav"""
    return re.sub(r"20\d{6}[_-]?\d{6}", "", name).lower()


def _envelope(path: Path, start: float, dur: float) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, start):.3f}", "-t", f"{dur:.3f}", "-i", str(path),
                          "-vn", "-ac", "1", "-ar", "8000", "-af", "highpass=f=150,lowpass=f=3500", "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    x = np.abs(np.frombuffer(raw, np.int16).astype(np.float32))
    n = len(x) // (8000 // ENV_RATE)
    if n < 10:
        return np.zeros(0)
    e = x[: n * (8000 // ENV_RATE)].reshape(n, -1).mean(axis=1)
    e = np.log1p(e)
    e -= np.convolve(e, np.ones(50) / 50, mode="same")  # רק השינויים (הברות), לא העוצמה הכללית
    return (e - e.mean()) / (e.std() + 1e-9)


def _match(probe_env: np.ndarray, search_env: np.ndarray) -> tuple[int, float]:
    """המיקום (בנקודות מעטפת) שבו probe מתאים הכי טוב בתוך search, ועוצמת ההתאמה."""
    n = len(search_env) - len(probe_env)
    if n <= 0 or len(probe_env) < 200:
        return 0, 0.0
    size = 1 << int(np.ceil(np.log2(len(search_env) + len(probe_env))))
    corr = np.fft.irfft(np.fft.rfft(search_env, size) * np.conj(np.fft.rfft(probe_env, size)), size)[: n + 1]
    k = int(np.argmax(corr))
    others = np.delete(corr, slice(max(0, k - 30), k + 30))
    strength = float((corr[k] - others.mean()) / (others.std() + 1e-9)) if len(others) > 10 else 0.0
    return k, strength


def _recordings(event_dir: Path) -> list[dict]:
    folder = event_dir / "audio"
    if not folder.is_dir():
        return []
    out = []
    for f in sorted(p for p in folder.iterdir() if p.suffix.lower() in AUDIO_EXT):
        c = _clock(f)
        d = _duration(f)
        if not d:
            continue
        if c is None:  # בלי שעה בשם: זמן השמירה של הקובץ = סוף ההקלטה
            c = datetime.fromtimestamp(f.stat().st_mtime - d)
        out.append({"file": f.name, "start": c, "dur": d})
    return out


def clip_offset(event_dir: Path, clip: str, near: float, log=print) -> dict | None:
    """{file, offset}: זמן בהקלטה = זמן בקליפ + offset. נשמר ב-work/audio_sync.json."""
    cache_path = event_dir / "work" / "audio_sync.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    recs = _recordings(event_dir)
    sig = [[r["file"], round(r["dur"])] for r in recs]
    if clip in cache and cache[clip].get("sig") == sig:
        return cache[clip].get("match")
    match = None
    cam = event_dir / "raw" / clip
    cam_clock = _clock(cam) or probe(cam).started_at
    if recs and cam_clock:
        probe_env = _envelope(cam, near, 30.0)
        best = None
        for r in recs:
            guess = (cam_clock - r["start"]).total_seconds() + near  # איפה הרגע הזה אמור להיות בהקלטה
            if guess < -COARSE_SEARCH or guess > r["dur"] + COARSE_SEARCH:
                continue
            a = max(0.0, guess - COARSE_SEARCH)
            env = _envelope(event_dir / "audio" / r["file"], a, 2 * COARSE_SEARCH + 30)
            k, strength = _match(probe_env, env)
            if strength and (best is None or strength > best[2]):
                best = (r["file"], a + k / ENV_RATE - near, strength)
        if best and best[2] >= MIN_PEAK:
            match = {"file": best[0], "offset": round(best[1], 3), "strength": round(best[2], 1)}
            log(f"  קול נקי: {clip[-10:-6]} סונכרן עם {best[0]} (התאמה {best[2]:.0f})")
        elif recs:
            log(f"  קול נקי: לא נמצאה התאמה בטוחה ל-{clip[-10:-6]} - נשאר הקול של המצלמה")
    cache[clip] = {"sig": sig, "match": match}
    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return match


def for_quote(event_dir: Path, clip: str, start: float, dur: float, log=print) -> dict | None:
    """{file, start}: מאיפה לקחת את הקול הנקי לציטוט, אחרי דיוק נוסף על הציטוט עצמו."""
    if not (event_dir / "audio").is_dir():
        return None
    m = clip_offset(event_dir, clip, start, log)
    if not m:
        return None
    # המקליט מחלק הקלטה ארוכה לקבצים של חצי שעה: הציטוט יכול ליפול בקובץ אחר מזה שסונכרן.
    # מחשבים את "סטיית השעון" מההתאמה, ומוצאים את הקובץ שבו הציטוט באמת נמצא.
    # רק קבצים של אותו מקליט (DJI_02 / DJI_03...): לכל מקליט שעון משלו, ומקליט אחר הוא מיקרופון של מישהו אחר
    recs = {r["file"]: r for r in _recordings(event_dir) if _device(r["file"]) == _device(m["file"])}
    # כשהמקליט מפצל, הקובץ הבא מתחיל בדיוק איפה שהקודם נגמר - אבל השעה בשם שלו לא מדויקת
    # (נמדד: סטייה של 2 שניות). לכן קובץ שממשיך קובץ קודם מקבל את שעת הסיום של הקודם.
    chain = sorted(recs.values(), key=lambda r: r["start"])
    for prev, r in zip(chain, chain[1:]):
        end = prev["start"] + timedelta(seconds=prev["dur"])
        if abs((r["start"] - end).total_seconds()) < 10:
            r["start"] = end
            r["continues"] = prev["file"]  # המשך רציף של אותה הקלטה
    cam = event_dir / "raw" / clip
    cam_clock = _clock(cam) or probe(cam).started_at
    if m["file"] not in recs or not cam_clock:
        return None
    err = m["offset"] - (cam_clock - recs[m["file"]]["start"]).total_seconds()
    for r in sorted(recs.values(), key=lambda r: r["file"] != m["file"]):
        guess = start + (cam_clock - r["start"]).total_seconds() + err
        if guess < 0 or guess + dur > r["dur"]:
            continue
        rec = event_dir / "audio" / r["file"]
        probe_env = _envelope(cam, start, dur)
        env = _envelope(rec, guess - FINE_SEARCH, dur + 2 * FINE_SEARCH)
        k, strength = _match(probe_env, env)
        if strength >= MIN_PEAK:
            at = guess - FINE_SEARCH + k / ENV_RATE
        elif r["file"] == m["file"] or _linked(recs, r["file"], m["file"]):
            # השוואה חלשה (ציטוט קצר, או רעש) - אבל זה אותו קובץ שסונכרן, או קובץ שממשיך אותו ברצף
            # (נמדד: הפיצול רציף לחלוטין), אז הסנכרון של הקליפ כולו מדויק גם כאן
            at = guess
        else:
            return None  # בקובץ אחר בלי אישור בהשוואה - לא מסתכנים
        return {"file": f"audio/{r['file']}", "start": round(max(0.0, at), 3)}
    return None
