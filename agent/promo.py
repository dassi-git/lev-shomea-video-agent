"""תקציר תדמיתי: סרטון קצבי שמראה את גודל האירוע ואת איכות התוכן.

מבנה (75 שניות לדוגמה):
  פתיח -> "חשיפה" של האולם (התרחקות מהקהל לתמונה רחבה)
  -> רצף קצבי: רבנים בתנועה וקהל בהתקרבויות, לסירוגין, חיתוכים חדים
  -> ציטוט 1 (שומעים את הדובר) -> רצף קצבי -> ציטוט 2 -> רצף קצר -> אולם רחב -> סגיר
ברצפים הקצביים הדוברים מוצגים בלי קול; את הקצב תיתן המוזיקה (בשלב הבא).

הרצה:  .venv\\Scripts\\python.exe promo.py <תיקיית האירוע> [שם הקובץ]
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from itertools import cycle
from pathlib import Path

from PIL import Image

import edit
import moves
import subtitles
import titles
from job import Job
from media import probe

INTRO_S, OUTRO_S = 3.5, 4.5   # פתיח קצר: ברשתות מחליטים בשתי השניות הראשונות
SPEAKER_SHOT = 2.6      # שוט של רב ברצף הקצבי
CROWD_SHOT = 3.0        # שוט קהל ברצף הקצבי
REVEAL_S, FINAL_S = 5.0, 4.5
SUMMARY_BRIDGE_S = 5.5    # סיכום תוכן: מעבר בין דובר לדובר (מקום למשפט הסבר על המסך)
CUT = 1 / titles.FPS    # "מעבר" של פריים אחד = חיתוך חד
FADE = 0.5
MIN_CROWD_SCORE = 6.0   # ציון מינימלי לצילום קהל (מתוך 10, לפי ניתוח התמונה)
WORKERS = max(2, min(4, (os.cpu_count() or 4) // 2))  # כמה קטעים נערכים במקביל

# סגנונות תנועה לצילומי קהל, מתחלפים כדי שלא ייראה חוזר
CROWD_MOVES = [
    {"zoom": (1.0, 1.35), "focus": ((0.5, 0.5), (0.5, 0.6))},     # התקרבות אל הקהל
    {"zoom": (1.3, 1.3), "focus": ((0.35, 0.55), (0.65, 0.55))},  # תזוזה לרוחב השורות
    {"zoom": (1.5, 1.15), "focus": ((0.6, 0.65), (0.5, 0.5))},    # התרחקות עדינה
    {"zoom": (1.15, 1.45), "focus": ((0.5, 0.45), (0.45, 0.65))}, # התקרבות לשורות הקדמיות
]


def verify_rhythm(event_dir: Path, log=print) -> dict:
    """בדיקת פנים לשוטים הקצרים של הדוברים: גם בתחילת השוט ובסופו (האמצע כבר נבדק בניתוח).

    נשמר ב-work/rhythm_faces.json; plan() מדלג על שוטים שנפסלו.
    """
    import vision
    from media import frame_at
    work = event_dir / "work"
    path = work / "rhythm_faces.json"
    done = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    a = json.loads((work / "analysis.json").read_text(encoding="utf-8"))
    todo = [m for m in a["moments"] if m["kind"] == "speaker" and f"{m['clip']}|{m['start']}" not in done]
    if todo:
        log(f"  בדיקת פנים לשוטים הקצרים: {len(todo)} שוטים")
        frames, owners = [], []
        for m in todo:
            mid = (m["start"] + m["end"]) / 2
            for dt in (-SPEAKER_SHOT / 2 + 0.25, SPEAKER_SHOT / 2 - 0.25):
                frames.append(frame_at(event_dir / "raw" / m["clip"], mid + dt, 480))
                owners.append(f"{m['clip']}|{m['start']}")
        ok = vision.check_faces(vision.anthropic.Anthropic(), frames, batch=True)
        for k in set(owners):
            done[k] = all(v for o, v in zip(owners, ok) if o == k)
        path.write_text(json.dumps(done, indent=1), encoding="utf-8")
    return done


def plan(event_dir: Path, job: Job) -> list[dict]:
    a = json.loads((event_dir / "work" / "analysis.json").read_text(encoding="utf-8"))
    moments = a["moments"]
    faces = event_dir / "work" / "rhythm_faces.json"
    if faces.exists():  # שוטים קצרים שבהם הפנים לא גלויות לכל אורכם - לא נכנסים לרצף
        ok = json.loads(faces.read_text(encoding="utf-8"))
        moments = [m for m in moments if m["kind"] != "speaker" or ok.get(f"{m['clip']}|{m['start']}", True)]
    speakers = sorted({m["clip"] for m in moments if m["kind"] == "speaker"})
    by_speaker = {s: sorted([m for m in moments if m["clip"] == s], key=lambda m: -m["score"]) for s in speakers}
    crowd = sorted((m for m in moments if m["kind"] == "crowd"), key=lambda m: -m["score"])
    good = [m for m in crowd if m["score"] >= MIN_CROWD_SCORE]
    if len(good) >= 3:  # צילומי קהל חלשים (פנים מוסתרות, רצפה ריקה) נכנסים רק אם אין ברירה
        crowd = good
    # "חובה לכלול": צילומי קהל שהמשתמש בחר - ראשונים בתור; כל השאר - שוט נפרד עם מוזיקה בלבד
    forced_crowd, forced_shots = _forced_items(event_dir, job, a)
    # תמונה שנכנסת כשוט נפרד לא תופיע שוב באמצע (אותה תמונה פעמיים)
    own = {_key(s) for s in forced_shots if s.get("src")}
    crowd = [m for m in crowd if _key(m) not in own] or crowd
    if forced_crowd:
        keys = {_key(m) for m in forced_crowd}
        crowd = forced_crowd + [m for m in crowd if _key(m) not in keys]
    # פתיחה וסיום: עדיף וידאו (תנועה אמיתית); תמונות סטילס משולבות באמצע
    # הפתיחה והסיום - לפי איכות (לא לפי בחירת המשתמש, שנכנסת בכל מקרה בהמשך)
    by_score = sorted(crowd, key=lambda m: -m["score"])
    ordered = [m for m in by_score if not m.get("src")] + [m for m in by_score if m.get("src")]
    reveal = ordered[0]
    # הסיום מסרטון אחר מהפתיחה (אחרת זה נראה כמו אותו שוט פעמיים)
    final = next((m for m in ordered[1:] if m["clip"] != reveal["clip"] and not m.get("src")),
                 ordered[1] if len(ordered) > 1 else ordered[0])
    crowd_pool = [m for m in crowd if m is not reveal and m is not final] or crowd
    if job.style == "summary":
        return _plan_summary(event_dir, job, reveal, final, crowd_pool, forced_crowd, forced_shots)

    # ציטוטים: אם הסוכן בחר לפי תוכן (quotes.py) - משתמשים בהם, בסדר שנקבע.
    # אחרת: הרגע הטוב ביותר באורך 5-9 שניות של כל דובר (לפי עוצמה ותנועה).
    quotes = []
    by_content = event_dir / "work" / "quotes.json"
    if by_content.exists():
        allq = json.loads(by_content.read_text(encoding="utf-8"))["quotes"]
        # עד 3 ציטוטים; קטע שהמשתמש בחר תמיד נשאר
        keep = [q for q in allq if q.get("forced")][:3]
        keep += [q for q in allq if not q.get("forced")][:3 - len(keep)]
        quotes = [q for q in allq if q in keep]
        for q in quotes:  # לא להראות ברצף הקצבי את אותו קטע של הציטוט
            by_speaker[q["clip"]] = [m for m in by_speaker.get(q["clip"], [])
                                     if m["end"] < q["start"] - 2 or m["start"] > q["end"] + 2]
    else:
        for s in reversed(speakers):
            q = next((m for m in by_speaker[s] if 5 <= m["end"] - m["start"] <= 9), None)
            if q:
                quotes.append(q)
                by_speaker[s].remove(q)

    speaker_iter = _round_robin([by_speaker[s] for s in speakers])
    crowd_iter = cycle(crowd_pool)
    move_iter = cycle(CROWD_MOVES)

    fixed = INTRO_S + REVEAL_S + FINAL_S + OUTRO_S + sum(q["end"] - q["start"] for q in quotes) \
        + sum(s["dur"] for s in forced_shots)
    fades = FADE * (3 + 2 * len(quotes) + len(forced_shots))  # כל מעבר רך "בולע" חצי שנייה מהאורך
    rhythm_budget = job.target_seconds - fixed + fades
    # חלוקת הזמן הקצבי לשלושה רצפים: 45% / 35% / 20%
    sections = [rhythm_budget * f for f in (0.45, 0.35, 0.20)]
    carry = 0.0  # מה שלא נוצל ברצף אחד עובר לבא אחריו

    seq = [{"type": "intro", "dur": INTRO_S, "into": FADE}]
    seq.append({"type": "move", **_crowd_ref(reveal), "dur": REVEAL_S, "zoom": (1.9, 1.0),
                "focus": ((0.55, 0.62), (0.5, 0.5)), "into": FADE})
    for k, budget in enumerate(sections):
        budget += carry
        used, use_speaker = 0.0, True
        while used < budget - 1.3:
            if use_speaker:
                m = next(speaker_iter, None)
                if m is None:
                    use_speaker = False
                    continue
                mid = (m["start"] + m["end"]) / 2
                # דחיפה קלה אל הדובר - נותן חיים לצילום קבוע
                seq.append({"type": "move", "clip": m["clip"], "start": round(mid - SPEAKER_SHOT / 2, 2),
                            "dur": SPEAKER_SHOT, "zoom": (1.0, 1.08), "focus": ((0.5, 0.4), (0.5, 0.38)),
                            "slow": 1.0, "into": CUT})
                used += SPEAKER_SHOT
            else:
                c = next(crowd_iter)
                seq.append({"type": "move", **_crowd_ref(c), "dur": CROWD_SHOT, **next(move_iter), "into": CUT})
                used += CROWD_SHOT
            use_speaker = not use_speaker
        carry = budget - used
        if k < len(quotes):
            q = quotes[k]
            seq.append({"type": "quote", "clip": q["clip"], "start": q["start"],
                        "dur": round(q["end"] - q["start"], 2), "into": FADE, "note": q["note"],
                        "text": q.get("text", "")})
    seq += forced_shots
    seq.append({"type": "move", **_crowd_ref(final), "dur": FINAL_S, "zoom": (1.0, 1.25),
                "focus": ((0.5, 0.5), (0.5, 0.55)), "into": FADE if forced_shots else CUT})
    seq.append({"type": "outro", "dur": OUTRO_S, "into": FADE})
    _add_covers(seq, crowd)
    _ensure_forced(seq, forced_crowd)
    _add_clean_audio(event_dir, seq)
    return seq


FORCED_PHOTO_S = 3.0     # תמונה שהמשתמש בחר, כשוט נפרד
FORCED_VIDEO_S = 4.0     # סרטון שהמשתמש בחר בלי טווח זמן
FORCED_RANGE_MAX = 12.0  # טווח זמן שהמשתמש בחר בסרטון שאינו דרשה - עד 12 שניות


def _key(m: dict) -> tuple:
    return (m.get("src") or "raw", m["clip"])


def _forced_items(event_dir: Path, job: Job, a: dict) -> tuple[list[dict], list[dict]]:
    """מתוך "חובה לכלול": (צילומי קהל - נכנסים בתוך הדיבור / ברצף כמו שאר הקהל, אבל ראשונים בתור;
    שוטים נפרדים עם מוזיקה בלבד - לכל מה שאינו קהל, כדי שלעולם לא יופיע אדם אחר בזמן שרב מדבר).
    קטעי דיבור של דוברים מטופלים כציטוטים ב-quotes.py."""
    if not job.must_include:
        return [], []
    from photos import CROWD_SHOTS  # noqa: F401
    kinds = {c["file"]: c["kind"] for c in a.get("clips", [])}
    crowd, shots = [], []

    def shot(ref: dict, dur: float, slow: float) -> dict:
        return {"type": "move", **ref, "dur": round(dur, 2), "zoom": (1.0, 1.12),
                "focus": ((0.5, 0.48), (0.5, 0.45)), "slow": slow, "into": FADE, "forced": True}

    for it in job.must_include:
        folder, _, name = it.get("file", "").partition("/")
        s, e = it.get("start"), it.get("end")
        if folder == "photos":
            if not (event_dir / "photos" / name).is_file():
                continue
            # תמונה שהמשתמש בחר: תמיד שוט נפרד לפני הסיום, עם מוזיקה בלבד (בקשה שלה - שאף רב לא מדבר עליה)
            shots.append(shot({"clip": name, "src": "photos", "start": 0.0}, FORCED_PHOTO_S, 1.0))
            continue
        if folder != "raw" or not (event_dir / "raw" / name).is_file():
            continue
        kind = kinds.get(name, "other")
        if kind == "speaker":
            continue  # ציטוט (quotes.py)
        dur = probe(event_dir / "raw" / name).duration
        if s is not None or e is not None:
            s = max(0.0, float(s or 0.0))
            e = min(dur, float(e) if e is not None else s + FORCED_VIDEO_S)
            if e - s >= 1.0:
                shots.append(shot({"clip": name, "start": round(s, 2)}, min(e - s, FORCED_RANGE_MAX), 1.0))
            continue
        best = max((m for m in a["moments"] if m["clip"] == name and m["kind"] == "crowd"),
                   key=lambda m: m["score"], default=None)
        if kind == "crowd" and best:
            crowd.append({**best, "score": max(best["score"], MIN_CROWD_SCORE), "forced": True})
        else:  # סרטון בלי רגע קהל מתאים - השניות מאמצע הסרטון, כשוט נפרד
            shots.append(shot({"clip": name, "start": round(max(0.0, dur / 2 - FORCED_VIDEO_S / 2), 2)},
                              min(FORCED_VIDEO_S, dur), 1.0))
    return crowd, shots


def _ensure_forced(seq: list[dict], forced_crowd: list[dict]) -> None:
    """רשת ביטחון: צילום קהל שהמשתמש בחר ולא נכנס לשום מקום (אין ציטוט ארוך מספיק וכו') -
    נכנס כשוט נפרד לפני השוט האחרון."""
    present = {_key(s) for s in seq if s["type"] == "move"}
    present |= {_key(c) for s in seq for c in (s.get("covers") or [])}
    for m in forced_crowd:
        if _key(m) in present:
            continue
        still = bool(m.get("src"))
        seq.insert(len(seq) - 2, {"type": "move", **_crowd_ref(m), "dur": FORCED_PHOTO_S if still else FORCED_VIDEO_S,
                                  "zoom": (1.0, 1.15), "focus": ((0.5, 0.5), (0.5, 0.45)), "into": FADE,
                                  "forced": True})
        present.add(_key(m))
    seq[-2]["into"] = FADE if seq[-3].get("forced") else seq[-2]["into"]


COVER_MIN_QUOTE = 5.0   # ציטוט מהאורך הזה ומעלה: באמצעו רואים את הקהל והדובר ממשיך לדבר
COVER_S = 3.2           # אורך צילום קהל בתוך ציטוט
COVER_LONG_S = 4.0      # בציטוט של 10 שניות ומעלה
PHOTO_COVER_S = 2.4     # תמונת סטילס: קצר יותר, כדי שלא ירגישו שזו תמונה קפואה
TWO_COVERS_FROM = 13.0  # ציטוט ארוך מזה - פעמיים קהל (שונה) בתוכו


def _add_clean_audio(event_dir: Path, seq: list[dict]) -> None:
    """אם יש הקלטות קול נפרדות (תיקיית audio) - לכל ציטוט מחפשים את הקטע המתאים בהן (קול נקי ומסונכרן)."""
    if not (event_dir / "audio").is_dir():
        return
    import audiosync
    for s in seq:
        if s["type"] == "quote":
            a = audiosync.for_quote(event_dir, s["clip"], s["start"], s["dur"], log=lambda m: print(m, flush=True))
            if a:
                s["audio"] = a


def _add_covers(seq: list[dict], crowd: list[dict]) -> None:
    """בציטוט ארוך - כמה שניות של פני הקהל בזמן שהדובר ממשיך לדבר (כמו בעריכה מקצועית).

    רק צילומי קהל (וידאו או תמונות קהל) - לעולם לא דובר אחר, כדי שלא יישמע רב אחד על תמונה של רב אחר.
    מתחיל אחרי שהשם של הדובר כבר ירד מהמסך (4 שניות), ונגמר לפחות שנייה לפני סוף הציטוט.
    """
    uniq: dict[tuple, dict] = {}
    for m in crowd:
        uniq.setdefault((*_key(m), m["start"]), m)
    crowd = list(uniq.values())
    used = {(s.get("clip"), s.get("start")) for s in seq if s["type"] == "move"}
    fresh = lambda ms: [m for m in ms if (m["clip"], m["start"]) not in used] + \
        [m for m in ms if (m["clip"], m["start"]) in used]
    # מכל סרטון קהל - רגע אחד בלבד (כמה רגעים מאותו סרטון נראים כמו אותו שוט שחוזר),
    # וסרטון שכבר מופיע בשוט נפרד (פתיחה / מעבר / סיום) - רק אם אין אחר
    used_clips = {s.get("clip") for s in seq if s["type"] == "move"}
    best_per_clip: dict[str, dict] = {}
    for m in sorted((m for m in crowd if not m.get("src")), key=lambda m: -m["score"]):
        best_per_clip.setdefault(m["clip"], m)
    # מה שהמשתמש סימן כחובה - ראשון בתור
    for m in crowd:
        if m.get("forced") and not m.get("src"):
            best_per_clip[m["clip"]] = m
    videos = sorted((m for m in best_per_clip.values() if m["clip"] not in used_clips),
                    key=lambda m: (not m.get("forced"), -m["score"]))
    repeat_videos = [m for m in best_per_clip.values() if m["clip"] in used_clips]  # רק אם נגמר כל השאר
    stills = fresh(sorted((m for m in crowd if m.get("src") and (m.get("shot") == "crowd_faces" or m.get("forced"))),
                          key=lambda m: (not m.get("forced"), -(m.get("faces") or 0), -m["score"])))
    # לסירוגין: צילום וידאו של הקהל ותמונה - מגוון, ותמונה לא מופיעה פעמיים (כל עוד יש מספיק)
    pool = []
    for i in range(max(len(videos), len(stills))):
        pool += ([videos[i]] if i < len(videos) else []) + ([stills[i]] if i < len(stills) else [])
    pool += repeat_videos
    seen: set[str] = set()
    k = 0
    for s in seq:
        if s["type"] != "quote":
            continue
        first = s["clip"] not in seen  # בקטע הראשון של דובר מופיע השם שלו - הקהל רק אחרי שהשם ירד
        seen.add(s["clip"])
        if s["dur"] < COVER_MIN_QUOTE or not pool:
            continue
        d = s["dur"]
        if d >= TWO_COVERS_FROM:
            starts = [max(4.2 if first else 2.0, d * 0.25), d * 0.62]
        else:
            starts = [max(4.2 if first else 1.8, d * (0.45 if first else 0.35))]
        covers = []
        for j, at in enumerate(starts):
            end_limit = (starts[j + 1] - 1.5) if j + 1 < len(starts) else d - 1.0  # הדובר נראה לפני ואחרי
            m = pool[k % len(pool)]
            # תמונת סטילס מוצגת קצר (2.4 שניות) - יותר מזה רואים שזו תמונה קפואה
            cap = PHOTO_COVER_S if m.get("src") else (COVER_LONG_S if d >= 10 else COVER_S)
            length = round(min(cap, end_limit - at), 2)
            if length < 2.0:
                continue
            k += 1
            zoom = (1.05, 1.2) if k % 2 else (1.2, 1.05)
            covers.append({**_crowd_ref(m), "at": round(at, 2), "dur": length, "zoom": zoom,
                           "focus": ((0.5, 0.5), (0.5, 0.45))})
        if covers:
            s["covers"] = covers


def _plan_summary(event_dir: Path, job: Job, reveal: dict, final: dict, crowd_pool: list[dict],
                  forced_crowd: list[dict] = (), forced_shots: list[dict] = ()) -> list[dict]:
    """סיכום תוכן: אותם רכיבים כמו התדמית (פתיח, משפטים על המסך, כתוביות, מוזיקה, לוגו, סגיר),
    אבל רוב הזמן הוא דברי הרבנים - כמה קטעים מכל דובר לפי סדר הדברים, עם צילומי קהל ביניהם,
    ושוט קהל ארוך יותר במעבר בין דובר לדובר (שם מופיע משפט הסבר)."""
    src = event_dir / "work" / "quotes.json"
    quotes = json.loads(src.read_text(encoding="utf-8"))["quotes"] if src.exists() else []
    if not quotes:
        raise RuntimeError("לא נמצאו קטעי דיבור לסיכום התוכן")
    by_clip: dict[str, list[dict]] = {}
    for q in quotes:
        by_clip.setdefault(q["clip"], []).append(q)
    # שוט המעבר ארוך (4-7 שניות): רק וידאו אמיתי. תמונת סטילס ארוכה נראית קפואה - היא נכנסת רק לשניות
    # ספורות בתוך הדיבור (_add_covers)
    vids = [m for m in crowd_pool if not m.get("src")] or crowd_pool
    # המעבר: מסרטון שאינו הפתיחה או הסיום, כשיש כזה
    # (מה שהמשתמש בחר - קודם)
    vids = sorted(vids, key=lambda m: (not m.get("forced"), m["clip"] in (reveal["clip"], final["clip"])))
    crowd_iter = cycle(vids)
    move_iter = cycle(CROWD_MOVES)

    def crowd(dur: float) -> dict:
        return {"type": "move", **_crowd_ref(next(crowd_iter)), "dur": dur, **next(move_iter), "into": FADE}

    seq = [{"type": "intro", "dur": INTRO_S, "into": FADE},
           {"type": "move", **_crowd_ref(reveal), "dur": REVEAL_S, "zoom": (1.9, 1.0),
            "focus": ((0.55, 0.62), (0.5, 0.5)), "into": FADE}]
    # קטעים של אותו דובר מתחברים ישירות (מעבר רך). את הקהל רואים בתוך הקטעים עצמם, בזמן
    # שהדובר ממשיך לדבר (_add_covers) - לא בשוטים נפרדים שבהם שומעים רק מוזיקה.
    # שוט קהל עם מוזיקה בלבד: רק בפתיחה, במעבר בין דובר לדובר (שם מופיע משפט הסבר) ובסיום.
    for si, clip in enumerate(sorted(by_clip)):  # שמות הקבצים לפי שעת הצילום = סדר הדוברים
        if si > 0:
            seq.append({**crowd(SUMMARY_BRIDGE_S), "bridge": True})
        for q in sorted(by_clip[clip], key=lambda q: q["start"]):
            seq.append({"type": "quote", "clip": q["clip"], "start": q["start"],
                        "dur": round(q["end"] - q["start"], 2), "into": FADE, "note": q["note"],
                        "text": q.get("text", "")})
    seq += list(forced_shots)
    seq.append({"type": "move", **_crowd_ref(final), "dur": FINAL_S, "zoom": (1.0, 1.25),
                "focus": ((0.5, 0.5), (0.5, 0.55)), "into": FADE})
    seq.append({"type": "outro", "dur": OUTRO_S, "into": FADE})
    # התאמה לאורך: שוטי המעבר בין דוברים מתארכים/מתקצרים (4-7 שניות); השארית מטופלת בשוט האחרון
    br = [s for s in seq if s.get("bridge")]
    if br:
        extra = (job.target_seconds - timeline(seq)[0]) / len(br)
        for s in br:
            s["dur"] = round(min(7.0, max(4.0, s["dur"] + extra)), 2)
    _add_covers(seq, [*forced_crowd, reveal, final, *crowd_pool])
    _ensure_forced(seq, list(forced_crowd))
    _add_clean_audio(event_dir, seq)
    return seq


def _crowd_ref(m: dict) -> dict:
    ref = {"clip": m["clip"], "start": m["start"], "slow": 0.5}
    if m.get("src"):
        ref["src"] = m["src"]  # תמונת סטילס מתיקיית photos
    return ref


def _round_robin(lists):
    lists = [list(l) for l in lists]
    while any(lists):
        for l in lists:
            if l:
                yield l.pop(0)


def timeline(seq: list[dict]) -> tuple[float, list[tuple[float, float]]]:
    """אורך כולל וחלונות הזמן של הציטוטים בסרטון הסופי."""
    offset, quotes = 0.0, []
    for i in range(1, len(seq)):
        offset += seq[i - 1]["dur"] - seq[i]["into"]
        if seq[i]["type"] == "quote":
            quotes.append((offset, offset + seq[i]["dur"]))
    return offset + seq[-1]["dur"], quotes


def watermark_png(logos: Image.Image | list[Image.Image], position: str, out: Path) -> None:
    """הלוגואים קטנים וקבועים בפינה (כמו בערוצי טלוויזיה), זה ליד זה, עם צל רך כדי שייראו על כל רקע.

    כל הלוגואים שנבחרו מופיעים לאורך כל הסרטון (לא רק הראשון)."""
    from PIL import ImageFilter
    W, H, margin, gap = titles.W, titles.H, 56, 22
    if isinstance(logos, Image.Image):
        logos = [logos]
    ims = []
    for logo in logos:
        h = 110 if logo.width < logo.height * 1.6 else 58      # לוגו עגול/ריבועי מול לוגו רחב
        w = int(logo.width * h / logo.height)
        if w > 360:
            w, h = 360, int(logo.height * 360 / logo.width)
        ims.append(logo.resize((w, h), Image.LANCZOS))
    total_w = sum(i.width for i in ims) + gap * (len(ims) - 1)
    row_h = max(i.height for i in ims)
    x0 = W - margin - total_w if "right" in position else margin
    y0 = margin if "top" in position else H - margin - row_h
    # בצד ימין: הלוגו הראשון הכי קרוב לפינה (קריאה מימין לשמאל)
    order = ims if "left" in position else list(reversed(ims))
    placed, x = [], x0
    for im in order:
        placed.append((im, x, y0 + (row_h - im.height) // 2))  # מיושרים לאמצע הגובה
        x += im.width + gap
    frame = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    mask = Image.new("L", (W, H))
    for im, x, y in placed:
        mask.paste(im.getchannel("A"), (x, y))
    # צל כהה ורך יותר: גם לוגו בהיר נקרא על רקע בהיר (קיר לבן, תאורה חזקה)
    shadow.putalpha(mask.filter(ImageFilter.GaussianBlur(10)).point(lambda v: min(255, int(v * 0.85))))
    frame.alpha_composite(shadow, (2, 3))
    for im, x, y in placed:
        frame.alpha_composite(im, (x, y))
    frame.putalpha(frame.getchannel("A").point(lambda v: int(v * 0.88)))  # מעט שקוף - לא מתחרה בתמונה
    frame.save(out)


def join(parts: list[Path], seq: list[dict], out: Path, bed: Path | None,
         bed_level: float = 0.55, bed_under_quote: float = 0.12,
         watermark: Path | None = None, story: tuple | None = None) -> None:
    """חיבור עם מעבר לכל קטע לפי סוגו (חיתוך חד / עמעום), ומוזיקה שיורדת מתחת לציטוטים."""
    inputs = []
    for p in parts:
        inputs += ["-i", str(p)]
    vf, af = [], []
    # השמע של כל קטע נחתך/מרופד בדיוק לאורך התמונה שלו - אחרת התמונה והשמע נפרדים
    for i, s in enumerate(seq):
        af.append(f"[{i}:a]aresample=48000,atrim=0:{s['dur']:.4f},apad=whole_dur={s['dur']:.4f},"
                  f"asetpts=PTS-STARTPTS[s{i}]")
    v_prev, a_prev, offset = "[0:v]", "[s0]", 0.0
    for i in range(1, len(parts)):
        d = seq[i]["into"]
        offset += seq[i - 1]["dur"] - d
        vf.append(f"{v_prev}[{i}:v]xfade=transition=fade:duration={d:.4f}:offset={offset:.4f}[v{i}]")
        af.append(f"{a_prev}[s{i}]acrossfade=d={d:.4f}[a{i}]")
        v_prev, a_prev = f"[v{i}]", f"[a{i}]"
    total, quote_windows = timeline(seq)
    graph = vf + af
    if bed:
        n = len(parts)
        inputs += ["-stream_loop", "-1", "-i", str(bed)]  # קטע קצר מהסרטון יחזור על עצמו
        # הנמכה הדרגתית (0.8 שניות) של המוזיקה לפני כל ציטוט, והחזרה הדרגתית אחריו - בלי "קפיצות"
        r = 0.8
        w = "0"
        for a, b in quote_windows:
            w = f"max({w},clip(min((t-{a - 0.1 - r:.2f})/{r},({b + 0.1 + r:.2f}-t)/{r}),0,1))"
        graph.append(
            f"[{n}:a]aresample=48000,aformat=channel_layouts=stereo,atrim=0:{total:.3f},asetpts=PTS-STARTPTS,"
            f"volume='{bed_level}-{bed_level - bed_under_quote:.3f}*{w}':eval=frame,"
            f"afade=t=in:d=0.8,afade=t=out:st={total - 3:.2f}:d=3[bed]"
        )
        graph.append(f"{a_prev}[bed]amix=inputs=2:normalize=0:duration=first[mix]")
        a_prev = "[mix]"
    if story and story[0]:
        # משפטים על המסך (cards.py): story = (cards, direction, colors, tmp_dir)
        import cards as cards_mod
        idx = sum(1 for x in inputs if x == "-i")
        c_inputs, c_graph, v_prev = cards_mod.overlay(story[0], story[1], story[2], story[3], idx, total, v_prev)
        inputs += c_inputs
        graph += c_graph
    if watermark:
        # מופיע אחרי הפתיח ונעלם לפני הסגיר (שבהם כבר יש לוגו גדול)
        idx = sum(1 for x in inputs if x == "-i")
        inputs += ["-loop", "1", "-t", f"{total:.3f}", "-i", str(watermark)]
        a0, a1 = seq[0]["dur"], total - seq[-1]["dur"]
        graph.append(f"[{idx}:v]format=rgba,fade=t=in:st={a0:.2f}:d=0.6:alpha=1,"
                     f"fade=t=out:st={a1 - 0.6:.2f}:d=0.6:alpha=1[wm]")
        graph.append(f"{v_prev}[wm]overlay=0:0:shortest=1[vwm]")
        v_prev = "[vwm]"
    graph.append(f"{a_prev}loudnorm=I=-16:TP=-1.5:LRA=11[aout]")
    subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", ";".join(graph),
                    "-map", v_prev, "-map", "[aout]", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                    "-movflags", "+faststart", str(out)], check=True)
    # בדיקת איכות: התמונה והשמע חייבים להיות באותו אורך, ובאורך המתוכנן
    v, a = _stream_duration(out, "v"), _stream_duration(out, "a")
    if abs(v - a) > 0.25 or abs(v - total) > 0.5:
        raise RuntimeError(f"הסרטון יצא פגום (תמונה {v:.1f} שניות, שמע {a:.1f}, מתוכנן {total:.1f}). "
                           "הקובץ לא נמסר; פנו לתמיכה.")


def _stream_duration(path: Path, kind: str) -> float:
    """אורך זרם התמונה (v) או השמע (a) - לא אורך הקובץ, שיכול להטעות."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", f"{kind}:0", "-show_entries",
                        "stream=duration", "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    try:
        return float(r.stdout.strip().splitlines()[0])
    except (ValueError, IndexError):
        return 0.0


def _music_credit(bed: Path | None) -> str:
    """הקרדיט של שיר מספריית המוזיקה; ריק למוזיקה שהועלתה או שה-AI חיבר."""
    import library
    if not bed or not library.INDEX.exists():
        return ""
    try:
        if Path(bed).resolve().parent != Path(library.LIBRARY).resolve():
            return ""
    except OSError:
        return ""
    idx = json.loads(library.INDEX.read_text(encoding="utf-8"))
    return idx.get(Path(bed).name, {}).get("credit", "")


def _from_library(event_dir: Path, job: Job, seq: list[dict], a: dict) -> Path | None:
    """ה-AI בוחר שיר מספריית המוזיקה המשותפת; הקרדיט נשמר ליד הסרטון."""
    import library
    total, quotes = timeline(seq)
    got = library.choose(event_dir / "work", total, quotes, job.event_notes, job.music_style,
                         [m["note"] for m in a["moments"]], log=lambda s: print(s, flush=True))
    if not got:
        return None
    path, credit = got
    if credit:
        (event_dir / "output").mkdir(exist_ok=True)
        (event_dir / "output" / "קרדיט מוזיקה.txt").write_text(
            "בפרסום הסרטון יש לכתוב בתיאור את השורה הבאה (תנאי הרישיון של המוזיקה):\n\n" + credit + "\n",
            encoding="utf-8")
        print(f"  קרדיט למוזיקה (חובה בפרסום): {credit}", flush=True)
    return path


def choose_music(event_dir: Path, job: Job, seq: list[dict], a: dict) -> Path | None:
    """לפי מה שהמשתמש בחר: קובץ שהעלה, בחירה מהספרייה, או מוזיקה שה-AI מחבר."""
    if job.music_mode == "file":
        return event_dir / job.music_file
    if job.music_mode == "library":
        return _from_library(event_dir, job, seq, a)
    if job.music_mode == "ai":
        import music

        total, quotes = timeline(seq)
        work = event_dir / "work"
        brief_path = work / "music_brief.txt"
        if brief_path.exists():
            brief = brief_path.read_text(encoding="utf-8")
        else:
            notes = [m["note"] for m in a["moments"]]
            brief = music.write_brief(total, quotes, job.event_notes, job.music_style, notes)
            brief_path.write_text(brief, encoding="utf-8")
        print(f"  מוזיקה: {brief}", flush=True)
        try:
            return music.compose(brief, total, work / "music")
        except Exception as e:  # חסימת נטפרי, עומס, בעיית רשת - הסרטון לא נכשל בגלל המוזיקה
            print(f"\n  ⚠ {e}\n", flush=True)
            print("  בינתיים הסוכן בוחר שיר מספריית המוזיקה.", flush=True)
            fallback = _from_library(event_dir, job, seq, a) or music.pick_from_folder(event_dir / "music")
            if fallback:
                print(f"  המוזיקה שנבחרה: {fallback.name}", flush=True)
            else:
                print("  ספריית המוזיקה ריקה - הסרטון ייצא בלי מוזיקה.", flush=True)
            return fallback
    return None


def make_ambience(event_dir: Path, a: dict, out: Path) -> Path | None:
    """שמע רקע בין הציטוטים.

    כלל: אסור להשמיע ברקע דיבור של דובר אחד בזמן שרואים דובר אחר.
    שמע האולם בצילומי הקהל כולל את קול הדובר דרך ההגברה, ולכן הוא לא משמש כרקע.
    עד שתהיה מוזיקה - הרקע שקט, ושומעים רק את הציטוטים עצמם (שמסונכרנים לתמונה).
    """
    return None


def _prepare(event_dir: Path) -> tuple[Job, list[dict], Path | None]:
    """התוכנית הסופית: סדר השוטים, המוזיקה, יישור לקצב ולאורך. זהה בהכנה מראש וברינדור."""
    job = Job.load(event_dir / "job.json")
    seq = plan(event_dir, job)
    a = json.loads((event_dir / "work" / "analysis.json").read_text(encoding="utf-8"))
    # המוזיקה נבחרת לפני הרינדור, כדי שהחיתוכים ייפלו על הקצב שלה
    bed = choose_music(event_dir, job, seq, a)
    if bed:
        import beats
        bpm, grid = beats.detect(bed)
        moved = beats.snap(seq, grid, titles.FPS)
        if bpm:
            print(f"  קצב המוזיקה: {bpm:.0f} BPM - {moved} חיתוכים הוזזו אל הביט", flush=True)
    # התאמה לאורך שהוגדר: השוט הרחב שלפני הסגיר מתקצר/מתארך (בין 2.5 ל-7 שניות)
    total, _ = timeline(seq)
    final = seq[-2]
    final["dur"] = round(min(7.0, max(2.5, final["dur"] - (total - job.target_seconds))), 2)
    return job, seq, bed


def _render_move(event_dir: Path, seg: dict, p: Path) -> None:
    """שוט בתנועה. נכתב לקובץ זמני ורק בסוף מקבל את שמו - קובץ חלקי לעולם לא ייחשב "מוכן"."""
    part = p.with_name(p.stem + ".part.mp4")
    moves.render_move(event_dir / seg.get("src", "raw") / seg["clip"], seg["start"], seg["dur"], part,
                      zoom=seg["zoom"], focus=seg["focus"], slow=seg.get("slow", 1.0), grade=edit.VF_GRADE)
    part.replace(p)


def _cover(event_dir: Path, quote: Path, c: dict, out: Path) -> Path:
    """מעל קטע הדיבור: כמה שניות של צילום קהל (עם מעבר רך), והקול של הדובר נשאר כמו שהוא."""
    shot = out.with_name(out.stem + "_shot.mp4")
    _render_move(event_dir, {**c}, shot)
    a, n = c["at"], c["dur"]
    graph = (f"[1:v]format=yuva420p,fade=t=in:st=0:d=0.35:alpha=1,fade=t=out:st={n - 0.35:.2f}:d=0.35:alpha=1,"
             f"setpts=PTS-STARTPTS+{a}/TB[c];[0:v][c]overlay=eof_action=pass:enable='between(t,{a},{a + n})',"
             f"format=yuv420p[v]")
    part = out.with_name(out.stem + ".part.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(quote), "-i", str(shot), "-filter_complex", graph,
                    "-map", "[v]", "-map", "0:a", "-r", f"{titles.FPS_NUM}/{titles.FPS_DEN}", "-c:v", "libx264",
                    "-preset", "medium", "-crf", "17", "-c:a", "copy", str(part)], check=True)
    part.replace(out)
    return out


_NOT_VISUAL = ("into", "bridge", "forced", "covers", "text", "note")


def _cache_path(tmp: Path, kind: str, key) -> Path:
    """כל שוט נשמר לפי התוכן שלו: שוט שלא השתנה (גם בגרסה מתוקנת, גם אם זז במקום) לא נערך שוב."""
    import hashlib
    h = hashlib.sha1(json.dumps(["v1", kind, key], sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]
    (tmp / "cache").mkdir(exist_ok=True)
    return tmp / "cache" / f"{kind}_{h}.mp4"


def _visual(seg: dict) -> dict:
    return {k: v for k, v in seg.items() if k not in _NOT_VISUAL}


def _place(cached: Path, target: Path) -> None:
    import shutil
    target.unlink(missing_ok=True)
    try:
        os.link(cached, target)  # בלי העתקה (אותו כונן)
    except OSError:
        shutil.copyfile(cached, target)


def _render_moves(event_dir: Path, seq: list[dict], tmp: Path, reuse: bool) -> None:
    """כל השוטים בתנועה, כמה במקביל (כל אחד הוא תהליך ffmpeg נפרד - התוצאה זהה לרינדור אחד-אחד)."""
    jobs = [(i, s, _cache_path(tmp, "move", _visual(s))) for i, s in enumerate(seq) if s["type"] == "move"]
    todo = [(i, s, c) for i, s, c in jobs if not c.exists()]
    if todo:
        print(f"  מרנדר {len(todo)} שוטים, {WORKERS} במקביל"
              + (f" ({len(jobs) - len(todo)} כבר מוכנים מקודם)" if len(jobs) > len(todo) else ""), flush=True)
        with ThreadPoolExecutor(WORKERS) as ex:
            for f in [ex.submit(_render_move, event_dir, s, c) for i, s, c in todo]:
                f.result()
    for i, s, c in jobs:
        _place(c, tmp / f"{i:02d}_move.mp4")


def _plan_files(event_dir: Path, seq: list[dict]) -> tuple[Path, bool]:
    work = event_dir / "work"
    tmp = work / "promo_segments"
    tmp.mkdir(parents=True, exist_ok=True)
    # אם התוכנית לא השתנתה מאז הרינדור הקודם - משתמשים שוב בקטעים המוכנים (חוסך דקות)
    plan_src = work / "promo_plan_src.json"
    same_plan = plan_src.exists() and json.loads(plan_src.read_text(encoding="utf-8")) == json.loads(json.dumps(seq))
    plan_src.write_text(json.dumps(seq, ensure_ascii=False, indent=1), encoding="utf-8")
    (work / "promo_plan.json").write_text(json.dumps(seq, ensure_ascii=False, indent=1), encoding="utf-8")
    return tmp, same_plan


def prerender(event_dir: Path) -> None:
    """רץ ברקע בזמן שהמשתמש בודק כתוביות: השוטים בתנועה לא תלויים בבדיקה, אז מכינים אותם כבר עכשיו."""
    job, seq, bed = _prepare(event_dir)
    tmp, same_plan = _plan_files(event_dir, seq)
    _render_moves(event_dir, seq, tmp, same_plan)


VERSIONS = "versions"  # work/versions/<שם הסרטון>.json - "המתכון" של כל סרטון, לשינויים בלי לערוך מחדש


def load_version(event_dir: Path, out_name: str) -> dict | None:
    p = event_dir / "work" / VERSIONS / (Path(out_name).stem + ".json")
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def render(event_dir: Path, out_name: str, version: dict | None = None) -> Path:
    """version: מתכון של סרטון קיים (אחרי שינויים) - נערך בדיוק לפיו: אותם שוטים, בלי בחירות חדשות."""
    import copy
    from dataclasses import asdict
    root = event_dir.parent.parent
    lib_dir = root / "brand" / "logos" / "ready"
    lib = json.loads((lib_dir / "library.json").read_text(encoding="utf-8"))
    colors = edit.brand_colors(lib)
    light = {e["file"]: e.get("light_variant") for e in lib.values()}

    if version:
        job = Job(**version["job"])
        seq = copy.deepcopy(version["seq"])
        bed = Path(version["bed"]) if version.get("bed") and Path(version["bed"]).exists() else None
    else:
        job, seq, bed = _prepare(event_dir)
    recipe_seq = copy.deepcopy(seq)  # לפני שהאורכים מתעדכנים לאורכים בפועל
    logos = [Image.open(lib_dir / f).convert("RGBA") for f in job.logos]
    logos_dark_bg = [Image.open(lib_dir / (light.get(f) or f)).convert("RGBA") for f in job.logos]
    work = event_dir / "work"
    tmp, same_plan = _plan_files(event_dir, seq)
    subtitle = date.fromisoformat(job.event_date).strftime("%B %d, %Y").replace(" 0", " ")
    if job.date_line.strip():  # שורת תאריך של המשתמש (למשל תאריך עברי) - במקום הלועזי או מתחתיו
        subtitle = [subtitle, job.date_line.strip()] if job.date_mode == "add" else [job.date_line.strip()]
    if version:
        subs = version.get("subtitles") if job.subtitle_language != "none" else None
    else:
        subs = subtitles.load_approved(event_dir, seq, job.subtitle_language)
    if job.subtitle_language != "none" and not subs:
        print("  שימו לב: אין כתוביות מאושרות לציטוטים - הסרטון ייצא בלי כתוביות.", flush=True)

    _render_moves(event_dir, seq, tmp, same_plan)
    credit = _music_credit(bed)  # מוזיקה מהספרייה: קרדיט קטן בתחתית מסך הסיום (תנאי הרישיון)
    # שם ותפקיד הדובר מופיעים רק בקטע הראשון שלו (בסיכום תוכן יש כמה קטעים לכל דובר)
    first_of_clip: dict[str, int] = {}
    for i, s in enumerate(seq):
        if s["type"] == "quote":
            first_of_clip.setdefault(s["clip"], i)

    def other(i: int, seg: dict) -> None:  # פתיח/סגיר/ציטוט נבנים תמיד (כותרת וכתוביות משתנות)
        p = tmp / f"{i:02d}_{seg['type']}.mp4"
        if seg["type"] == "intro":
            if job.intro_items:  # פתיחה מותאמת: לוגואים / טקסט זה לצד זה
                def logo_file(f: str) -> Path:  # הגרסה הבהירה, שנראית טוב על הרקע הירוק
                    f = Path(f).name
                    return lib_dir / (light.get(f) or f)
                ok = [it for it in job.intro_items
                      if (it.get("logo") and logo_file(it["logo"]).exists()) or str(it.get("text", "")).strip()]

                def part(it):
                    return Image.open(logo_file(it["logo"])).convert("RGBA") if it.get("logo") else it["text"]
                top = [part(it) for it in ok if it.get("top")]
                lk = titles.lockup([part(it) for it in ok if not it.get("top")], colors, top=top)
                titles.intro(p, lk, job.event_title or "Lev Shomea", subtitle, colors, seg["dur"],
                             logo_h=min(lk.height, 500 if top else 420))
            else:
                titles.intro(p, logos[0], job.event_title or "Lev Shomea", subtitle, colors, seg["dur"])
        elif seg["type"] == "outro":
            titles.outro(p, logos_dark_bg, job.outro_line, colors, seg["dur"], credit=credit)
        elif seg["type"] == "quote":
            key = _visual(seg)
            raw_q = _cache_path(tmp, "quote", key)
            if not raw_q.exists():
                part = raw_q.with_name(raw_q.stem + ".part.mp4")
                edit.render_segment({**seg, "type": "speaker"}, event_dir / "raw", part)
                part.replace(raw_q)
            # הדובר ממשיך לדבר בזמן שרואים את פני הקהל
            done = []
            for c in seg.get("covers") or ([seg["cover"]] if seg.get("cover") else []):
                done.append(c)
                nxt = _cache_path(tmp, "quotecov", [key, done])
                raw_q = nxt if nxt.exists() else _cover(event_dir, raw_q, c, nxt)
            q = next((x for x in subs["quotes"] if x["index"] == i), None) if subs else None
            if q:
                if first_of_clip.get(seg["clip"]) != i:
                    q = {**q, "speaker_name": "", "speaker_title": ""}
                subtitles.burn(raw_q, q, subs["direction"], colors, p)
            else:
                p.write_bytes(raw_q.read_bytes())

    rest = [(i, s) for i, s in enumerate(seq) if s["type"] != "move"]
    print(f"  פתיח, סגיר וציטוטים: {len(rest)} קטעים במקביל", flush=True)
    with ThreadPoolExecutor(WORKERS) as ex:
        for f in [ex.submit(other, i, s) for i, s in rest]:
            f.result()

    parts = []
    for i, seg in enumerate(seq):
        p = tmp / f"{i:02d}_{seg['type']}.mp4"
        parts.append(p)
        seg["dur"] = round(_stream_duration(p, "v"), 4)  # האורך בפועל, כדי שהמעברים יתוזמנו בדיוק

    out = event_dir / "output" / out_name
    print("  מחבר את כל הקטעים...", flush=True)
    wm = None
    if job.watermark and job.logos:
        wm = work / "watermark.png"
        watermark_png(logos_dark_bg, job.watermark_position, wm)  # כל הלוגואים שנבחרו, לאורך כל הסרטון
    import cards as cards_mod
    if version:
        cd = version.get("cards") or {}
        story_cards = [] if job.subtitle_language == "none" else \
            [{**s, "text": d["text"]} for s, d in zip(cards_mod.slots(seq), cd.get("slots", [])) if d.get("text")]
    else:
        story_cards = cards_mod.load_approved(event_dir, job, seq)
        cp = work / "cards.json"
        cd = json.loads(cp.read_text(encoding="utf-8")) if story_cards and cp.exists() else \
            {"slots": [{**s, "text": ""} for s in cards_mod.slots(recipe_seq)]}
    if story_cards:
        print(f"  משפטים על המסך: {len(story_cards)}", flush=True)
    join(parts, seq, out, bed, watermark=wm,
         story=(story_cards, job.text_direction, colors, work / "cards"))
    # המתכון של הסרטון - כדי שאפשר יהיה לשנות בו דברים (לוגו, שפה, כותרת...) בלי לבחור ולערוך הכול מחדש
    vdir = work / VERSIONS
    vdir.mkdir(exist_ok=True)
    (vdir / (Path(out_name).stem + ".json")).write_text(json.dumps({
        "name": out_name, "from": (version or {}).get("name"), "job": asdict(job), "seq": recipe_seq,
        "bed": str(bed) if bed else None, "subtitles": subs, "cards": cd,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    ev = Path(sys.argv[1])
    path = render(ev, sys.argv[2] if len(sys.argv) > 2 else "promo_v1.mp4")
    print(f"\nהתקציר מוכן: {path} ({probe(path).duration:.1f} שניות)")
