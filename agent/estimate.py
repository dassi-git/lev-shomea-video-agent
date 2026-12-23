"""הערכת עלות וזמן לפני יצירת סרטון, ורישום של מה שהיה בפועל אחרי.

ההערכה בנויה משני חלקים:
1. ניתוח חומר חדש (רק מה שעוד לא נותח באירוע הזה): גיליונות של 9 פריימים / 9 תמונות -> Claude.
   המחירים לגיליון נמדדו בהרצות אמיתיות (דצמבר 2026).
2. החלק הקבוע של כל הרצה (בחירת ציטוטים, כתוביות, משפטים על המסך, מוזיקה, עריכה) -
   לפי ההרצות הקודמות של הסוכן (run_history.json), ועד שיש מספיק הרצות - לפי מדידות ידועות.
"""
from __future__ import annotations

import json
import math
import statistics
import zipfile
from datetime import datetime
from pathlib import Path

USD_TO_ILS = 3.45
HISTORY = Path(__file__).resolve().parent / "run_history.json"

VIDEO_EXT = {".mp4", ".mov", ".mts", ".m4v", ".avi", ".mkv"}
PHOTO_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

# נמדד בהרצות אמיתיות
SHEET_USD = 0.024          # גיליון פריימים מסרטון, קריאה רגילה (מצב מהיר)
SHEET_USD_BATCH = 0.012    # אותו גיליון בבאץ' (מצב חסכוני) - חצי מחיר
PHOTO_SHEET_USD = 0.034    # גיליון של 9 תמונות סטילס (גדולות יותר)
FACE_SHEETS = 8            # בדיקת פנים לקליפ של דובר (24 רגעים x 3 פריימים)
MB_PER_SEC = 2.5           # הערכת אורך סרטון לפי גודל הקובץ (DJI 4K), כשהוא עוד בתוך ZIP
FIXED_USD = (0.05, 0.45)   # בחירת ציטוטים + כתוביות + משפטים + מוזיקה (ליד 0 אם שום דבר לא השתנה)
FIXED_MIN = (4.0, 8.0)     # הכנת הבדיקה + עריכה, בלי ניתוח חומר חדש (עד שיש היסטוריה)
BATCH_WAIT_MIN = (2.0, 6.0)  # המתנה בתור בבאץ'
PARALLEL = 6


def _sheets_for(duration: float) -> int:
    n = int(min(126, max(9, duration)))
    n = max(1, min(n, int(duration * 2)))
    return math.ceil(n / 9)


def _duration(path: Path) -> float:
    try:
        from media import probe
        return probe(path).duration
    except Exception:
        return path.stat().st_size / 1e6 / MB_PER_SEC


def _new_material(event_dir: Path) -> dict:
    """מה עוד לא נותח: סרטונים (אורך בשניות) ותמונות - כולל מה שמחכה בתוך ZIP או בתיקיות לא מסודרות."""
    work = event_dir / "work"
    vision_done = {p.name.replace(".vision.json", "") for p in (work / "vision").glob("*.vision.json")} \
        if (work / "vision").is_dir() else set()
    photo_cache = {}
    if (work / "photos.json").exists():
        try:
            photo_cache = json.loads((work / "photos.json").read_text(encoding="utf-8"))
        except Exception:
            photo_cache = {}
    videos, photos, zipped_mb = [], 0, 0.0
    # עותק של סרטון שכבר נמצא ב-raw (למשל "-001" מהורדה חוזרת) - המיון ימחק אותו, הוא לא חומר חדש
    raw_sizes = {p.stat().st_size for p in (event_dir / "raw").iterdir() if p.is_file()} \
        if (event_dir / "raw").is_dir() else set()
    for f in event_dir.rglob("*"):
        rel = f.relative_to(event_dir).parts
        if not f.is_file() or rel[0] in ("work", "output", "music"):
            continue
        ext = f.suffix.lower()
        if ext in VIDEO_EXT:
            if rel[0] != "raw" and f.stat().st_size in raw_sizes:
                continue
            if f.stem not in vision_done:
                videos.append(_duration(f) if rel[0] == "raw" else f.stat().st_size / 1e6 / MB_PER_SEC)
        elif ext in PHOTO_EXT:
            if "faces" not in photo_cache.get(f.name, {}):
                photos += 1
        elif ext == ".zip":
            zipped_mb += f.stat().st_size / 1e6
            try:
                with zipfile.ZipFile(f) as z:
                    for i in z.infolist():
                        e = Path(i.filename).suffix.lower()
                        if e in VIDEO_EXT and Path(i.filename).stem not in vision_done \
                                and i.file_size not in raw_sizes:
                            videos.append(i.file_size / 1e6 / MB_PER_SEC)
                        elif e in PHOTO_EXT and "faces" not in photo_cache.get(Path(i.filename).name, {}):
                            photos += 1
            except zipfile.BadZipFile:
                pass
    return {"videos": videos, "photos": photos, "zipped_mb": zipped_mb}


def _history_fixed() -> tuple[tuple[float, float], tuple[float, float]] | None:
    """טווח הזמן והעלות של הרצות קודמות שלא היה בהן חומר חדש."""
    runs = [r for r in _load_history() if not r.get("new_material") and r.get("work_s")]
    if len(runs) < 3:
        return None
    mins = sorted(r["work_s"] / 60 for r in runs[-12:])
    usd = sorted(r.get("usd", 0) for r in runs[-12:])
    med_m, med_u = statistics.median(mins), statistics.median(usd)
    return (max(1.0, med_m * 0.75), max(mins[-1], med_m * 1.3)), (0.0, max(usd[-1], med_u * 1.5, 0.05))


def estimate(event_dir: Path, speed: str = "economy") -> dict:
    m = _new_material(event_dir)
    fast = speed == "fast"
    clip_sheets = [_sheets_for(d) for d in m["videos"]]
    face_sheets = sum(FACE_SHEETS for d in m["videos"] if d > 300)  # קליפ ארוך = כנראה דרשה
    vid_sheets = sum(clip_sheets) + face_sheets
    photo_groups = math.ceil(m["photos"] / 9)

    usd_new = vid_sheets * (SHEET_USD if fast else SHEET_USD_BATCH) + photo_groups * PHOTO_SHEET_USD

    # זמן לניתוח החומר החדש (הכול רץ במקביל: קליפים, תמונות)
    t_new = 0.0
    if m["zipped_mb"]:
        t_new += m["zipped_mb"] / 150 / 60 + 0.3           # פתיחת ZIP והעברה לתיקיות
    if m["videos"]:
        t_signals = sum(m["videos"]) * 0.08 / 60             # ניתוח קול ותנועה מקומי
        if fast:
            t_vision = max(math.ceil(s / PARALLEL) for s in clip_sheets) * 0.4 + (0.6 if face_sheets else 0)
        else:
            t_vision = (BATCH_WAIT_MIN[0] + BATCH_WAIT_MIN[1]) / 2 * (1.5 if face_sheets else 1)
        t_new += max(t_signals, 0) + t_vision
    if photo_groups:
        t_photos = math.ceil(photo_groups / PARALLEL) * 0.5 + m["photos"] * 0.004
        t_new = max(t_new, t_photos + (m["zipped_mb"] / 150 / 60 if m["zipped_mb"] else 0))

    hist = _history_fixed()
    (fix_t, fix_u) = hist if hist else (FIXED_MIN, FIXED_USD)
    lo_t, hi_t = fix_t[0] + t_new * 0.75, fix_t[1] + t_new * 1.4
    lo_u, hi_u = fix_u[0] + usd_new * 0.8, fix_u[1] + usd_new * 1.25

    parts = []
    if m["videos"]:
        parts.append(f"{len(m['videos'])} סרטונים חדשים")
    if m["photos"]:
        parts.append(f"{m['photos']} תמונות חדשות")
    return {
        "new_material": bool(m["videos"] or m["photos"]),
        "new_desc": " ו-".join(parts),
        "min_low": round(lo_t), "min_high": max(round(hi_t), round(lo_t) + 1),
        "usd_low": round(lo_u, 2), "usd_high": round(hi_u, 2),
        "ils_low": round(lo_u * USD_TO_ILS, 1), "ils_high": round(hi_u * USD_TO_ILS, 1),
        "from_history": bool(hist),
        "fast_saves_min": round(sum(BATCH_WAIT_MIN) / 2 * (1.5 if face_sheets else 1)) if m["videos"] and not fast else 0,
    }


def _load_history() -> list[dict]:
    if HISTORY.exists():
        try:
            return json.loads(HISTORY.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def record(event: str, new_material: bool, work_s: float, usd: float, speed: str) -> None:
    """רישום הרצה שהסתיימה - כדי שההערכות הבאות יתבססו על הזמנים האמיתיים של המחשב הזה."""
    h = _load_history()
    h.append({"time": datetime.now().isoformat(timespec="seconds"), "event": event, "speed": speed,
              "new_material": new_material, "work_s": round(work_s), "usd": round(usd, 4)})
    HISTORY.write_text(json.dumps(h[-200:], ensure_ascii=False, indent=1), encoding="utf-8")
