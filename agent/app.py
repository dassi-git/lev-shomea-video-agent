"""מסך הפעלה של הסוכן: טופס בעברית שנפתח בדפדפן ורץ רק על המחשב הזה (127.0.0.1).

הפעלה: לחיצה כפולה על "הפעלת הסוכן.bat" בתיקיית הפרויקט.
המשתמש בוחר אירוע, ממלא פרטים, והסוכן מריץ: לוגואים -> ניתוח החומר -> עריכה -> סרטון.
"""
from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
import traceback
import urllib.parse
import webbrowser
from dataclasses import asdict
from datetime import date, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from job import SUBTITLE_LANGUAGES, Job  # noqa: F401

AGENT = Path(__file__).resolve().parent
ROOT = AGENT.parent
EVENTS = ROOT / "events"
LOGO_SRC = ROOT / "brand" / "logos" / "source"
LOGO_LIB = ROOT / "brand" / "logos" / "ready"
VIDEO_EXT = {".mp4", ".mov", ".mts", ".m4v", ".avi", ".mkv"}
PHOTO_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}

STATE = {"running": False, "log": [], "result": None, "error": None, "event": None, "review": None}
LOCK = threading.Lock()
TEE_LOCK = threading.Lock()


# ---------- מידע לטופס ----------

def _files(folder: Path, exts: set[str]) -> list[str]:
    if not folder.is_dir():
        return []
    return sorted(p.name for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts)


def events() -> list[dict]:
    EVENTS.mkdir(exist_ok=True)
    out = []
    for d in sorted((p for p in EVENTS.iterdir() if p.is_dir()), reverse=True):
        job = None
        if (d / "job.json").exists():
            try:
                job = json.loads((d / "job.json").read_text(encoding="utf-8"))
            except Exception:
                job = None
        out.append({
            "name": d.name,
            "videos": len(_files(d / "raw", VIDEO_EXT)),
            "photos": len(_files(d / "photos", PHOTO_EXT)),
            "files": {"raw": _files(d / "raw", VIDEO_EXT), "photos": _files(d / "photos", PHOTO_EXT)},
            # חומר שהועתק ועוד לא מוין (ZIP, תיקיות) - אפשר למיין עכשיו כדי לבחור ממנו
            "unsorted": sum(1 for p in d.iterdir() if p.is_file()
                            and p.suffix.lower() in VIDEO_EXT | PHOTO_EXT | AUDIO_EXT | {".zip"})
                        + sum(1 for p in d.iterdir() if p.is_dir() and p.name not in
                              ("raw", "photos", "audio", "music", "output", "work")),
            "music": _files(d / "music", AUDIO_EXT),
            "outputs": _files(d / "output", {".mp4"}),
            # סרטונים שנשמר להם "מתכון" - אפשר לשנות בהם דברים בלי לערוך הכול מחדש
            "editable": [p.stem + ".mp4" for p in (d / "work" / "versions").glob("*.json")
                         if (d / "output" / (p.stem + ".mp4")).exists()],
            "analyzed": (d / "work" / "analysis.json").exists(),
            "job": job,
        })
    return out


def _event_file(event: str, rel: str) -> Path | None:
    """קובץ בתוך raw / photos של אירוע (בלי אפשרות לצאת מהתיקייה)."""
    folder, _, name = rel.partition("/")
    ev = EVENTS / Path(event).name
    f = ev / folder / Path(name).name
    return f if folder in ("raw", "photos") and ev != EVENTS and f.is_file() else None


def _thumb(f: Path, t: float = 0.0) -> bytes:
    import hashlib
    cache = f.parent.parent / "work" / "thumbs"
    key = hashlib.md5(f"{f.parent.name}/{f.name}|{f.stat().st_size}|{t:.1f}".encode()).hexdigest()[:16]
    out = cache / f"{key}.jpg"
    if out.is_file():
        return out.read_bytes()
    cache.mkdir(parents=True, exist_ok=True)
    if f.suffix.lower() in VIDEO_EXT:
        import media
        data = media.frame_at(f, t if t > 0 else 2.0, width=320)
        if not data:
            data = media.frame_at(f, 0.0, width=320)
    else:
        import io
        from PIL import Image, ImageOps
        im = Image.open(f)
        im.draft("RGB", (640, 640))
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((320, 320))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=80)
        data = buf.getvalue()
    out.write_bytes(data)
    return data


def logos() -> list[dict]:
    path = LOGO_LIB / "library.json"
    if not path.exists():
        return []
    lib = json.loads(path.read_text(encoding="utf-8"))
    return [{"file": e["file"], "name": Path(e["file"]).stem, "review": e.get("needs_review", False)}
            for e in lib.values()]


def refresh_logos() -> None:
    """מעבד לוגואים חדשים מתיקיית source (לוגו שכבר עובד - מדולג)."""
    if LOGO_SRC.is_dir() and any(LOGO_SRC.iterdir()):
        import logos as logo_lib
        logo_lib.main(LOGO_SRC, LOGO_LIB)


# ---------- הרצת הסוכן ----------

class _Tee:
    """כל מה שהסוכן מדפיס נשמר גם ביומן שמוצג בדפדפן."""

    def __init__(self, orig):
        self.orig, self.buf = orig, ""

    def write(self, s):
        try:
            self.orig.write(s)
        except Exception:
            pass
        with TEE_LOCK:
            self.buf += s
            while "\n" in self.buf:
                line, self.buf = self.buf.split("\n", 1)
                if line.strip():
                    with LOCK:
                        STATE["log"].append(line.rstrip())
        return len(s)

    def flush(self):
        try:
            self.orig.flush()
        except Exception:
            pass


def log(msg: str) -> None:
    print(msg, flush=True)


_STAGE = {"name": None, "t": 0.0}


def stage(name: str | None) -> None:
    """רושם ביומן כמה זמן לקח השלב הקודם, ומתחיל את הבא (None = סיום)."""
    now = time.monotonic()
    if _STAGE["name"]:
        s = now - _STAGE["t"]
        log(f"  ⏱ {_STAGE['name']}: {s / 60:.1f} דקות" if s >= 60 else f"  ⏱ {_STAGE['name']}: {s:.0f} שניות")
    _STAGE.update(name=name, t=now)


PRERENDER: dict = {"thread": None}


def start_prerender(event_dir: Path) -> None:
    """בזמן שהמשתמש בודק כתוביות - עורכים כבר את השוטים שלא תלויים בבדיקה."""
    old = PRERENDER["thread"]
    if old and old.is_alive():
        old.join()

    def work():
        t = time.monotonic()
        try:
            import promo
            promo.prerender(event_dir)
            log(f"  ✓ השוטים נערכו מראש בזמן הבדיקה ({(time.monotonic() - t) / 60:.1f} דקות)")
        except Exception as e:  # לא נורא - הם ייערכו אחרי האישור
            log(f"  (העריכה המוקדמת לא הושלמה: {e} - השוטים ייערכו אחרי האישור)")

    th = threading.Thread(target=work, daemon=True)
    PRERENDER["thread"] = th
    th.start()


def pipeline(event_dir: Path, job: Job) -> None:
    orig = sys.__stdout__
    try:
        import usage
        usage.reset()
        stage("מיון החומר")
        import intake  # חומר לא מסודר (תיקיות בתוך תיקיות, ZIP מהדרייב) -> raw / photos / audio
        intake.sort_event(event_dir, log=log)
        if not _files(event_dir / "raw", VIDEO_EXT):
            raise RuntimeError("לא נמצאו סרטונים באירוע (גם אחרי מיון החומר)")
        stage("לוגואים")
        log("שלב 1 מתוך 3: בדיקת ספריית הלוגואים")
        refresh_logos()
        stage("ניתוח החומר")
        log("שלב 2 מתוך 3: ניתוח החומר המצולם (בפעם הראשונה לאירוע זה לוקח זמן - אפשר להשאיר את המחשב לעבוד)")
        import analyze
        r = analyze.run(event_dir)
        log(f"  נמצאו {len(r['moments'])} רגעים טובים")
        if job.style in ("promo", "summary"):
            import promo
            if job.style == "promo":  # בסיכום תוכן אין שוטים קצרים של דוברים
                stage("בדיקת פנים בשוטים הקצרים")
                promo.verify_rhythm(event_dir, log=log)
            stage("בחירת ציטוטים")
            log("בחירת ציטוטים לפי התוכן")
            import quotes
            sel = quotes.select(event_dir, job, log=log)
            if sel.get("main_message_he"):
                log(f"  המסר שהסוכן זיהה: {sel['main_message_he']}")
            for q in sel["quotes"]:
                log(f"  ציטוט נבחר: \"{q['text']}\" - {q['why_he']}")
        if job.style in ("promo", "summary") and job.subtitle_language != "none":
            stage("כתוביות, זיהוי דוברים ומשפטים על המסך")
            log("הכנת כתוביות לציטוטים")
            import promo
            import subtitles
            seq = promo.plan(event_dir, job)
            import cards
            import speakers
            # שלוש המשימות לא תלויות זו בזו - רצות במקביל (אותן בקשות, רק בלי לחכות בתור)
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=3) as pool:
                f_sub = pool.submit(subtitles.draft, event_dir, job, seq, log=log)
                f_spk = pool.submit(speakers.identify, event_dir, job, log=log)
                f_card = pool.submit(cards.draft, event_dir, job, seq, log=log)
                data, known, cd = f_sub.result(), f_spk.result(), f_card.result()
            data["approved"] = False  # תמיד מציגים לבדיקה לפני הרינדור
            for q in data["quotes"]:  # שם ותפקיד לפי סדר הדיבור והמלל החופשי (המשתמש מאשר במסך הבדיקה)
                s = known.get(q["clip"])
                if s and s.get("name") and s.get("confidence") in ("high", "medium", "confirmed"):
                    q["speaker_name"], q["speaker_title"] = s["name"], s.get("title", "")
                    q["speaker_reason_he"] = s.get("reason_he", "")
                    q["speaker_confirmed"] = s.get("confidence") == "confirmed"
            data["people"] = speakers.people(known)
            data["cards"] = cd["slots"]
            data["title"] = job.event_title or cd.get("title", "")
            data["closing"] = job.outro_line or cd.get("closing", "")
            stage(None)
            with LOCK:
                STATE["review"] = data
                STATE["t_review"] = time.time()  # מכאן הסוכן מחכה לבדיקה - לא נספר בזמן העבודה שלו
            log("הכתוביות מוכנות לבדיקה - גללו למטה, בדקו, תקנו ואשרו")
            log_cost(event_dir, "עד בדיקת הכתוביות")
            log("  בזמן שאתם בודקים, הסוכן כבר עורך את השוטים שלא תלויים בבדיקה")
            start_prerender(event_dir)
            return
        render_stage(event_dir, job)
    except Exception as e:
        traceback.print_exc(file=orig)
        with LOCK:
            STATE["error"] = str(e) or e.__class__.__name__
    finally:
        with LOCK:
            STATE["running"] = False


def render_after_review(event_dir: Path, job: Job) -> None:
    orig = sys.__stdout__
    try:
        render_stage(event_dir, job)
    except Exception as e:
        traceback.print_exc(file=orig)
        with LOCK:
            STATE["error"] = str(e) or e.__class__.__name__
    finally:
        with LOCK:
            STATE["running"] = False


def render_stage(event_dir: Path, job: Job) -> None:
    th = PRERENDER["thread"]
    if th and th.is_alive():  # לא לערוך במקביל לעריכה המוקדמת (אותם קבצים)
        log("  מחכה לסיום העריכה המוקדמת...")
        th.join()
    stage("עריכה")
    log("שלב 3 מתוך 3: עריכה")
    name = f"{job.style}_{datetime.now():%Y-%m-%d_%H-%M}.mp4"
    import promo  # תדמית וסיכום תוכן נערכים באותו מנגנון - כל הרכיבים זהים
    out = promo.render(event_dir, name)
    with LOCK:
        STATE["result"] = str(out)
    log(f"הסרטון מוכן: {out.name}")
    stage(None)
    log_cost(event_dir, "סרטון מלא")
    _finish_summary(event_dir)


def _finish_summary(event_dir: Path, record: bool = True) -> None:
    """עלות וזמן בפועל: זמן העבודה של הסוכן, בלי הזמן שחיכה לבדיקת הכתוביות."""
    import estimate
    import usage
    now = time.time()
    with LOCK:
        t0, tr, ta = STATE.get("t_start") or now, STATE.get("t_review"), STATE.get("t_approve")
        est, speed = STATE.get("estimate") or {}, STATE.get("speed", "economy")
    work_s = (tr - t0) + (now - ta) if tr and ta else now - t0
    wait_s = (ta - tr) if tr and ta else 0
    usd = usage.summary()["usd"]
    summary = {"usd": round(usd, 2), "ils": round(usd * estimate.USD_TO_ILS, 1),
               "work_min": round(work_s / 60, 1), "wait_min": round(wait_s / 60, 1),
               "estimate": est}
    with LOCK:
        STATE["summary"] = summary
    log(f"  ⏱ זמן העבודה של הסוכן: {work_s / 60:.1f} דקות (בנוסף {wait_s / 60:.1f} דקות של בדיקת הכתוביות)")
    if not record:  # שינוי בסרטון קיים - לא נכנס להיסטוריה של ההערכות (זו לא הרצה מלאה)
        return
    try:
        estimate.record(event_dir.name, bool(est.get("new_material")), work_s, usd, speed)
    except Exception:
        pass


def log_cost(event_dir: Path, stage: str) -> None:
    import usage
    s = usage.save(event_dir, stage)
    log(f"  עלות Claude בהרצה הזו ({stage}): ${s['usd']:.2f} (כ-{s['usd'] * 3.45:.2f} ₪), {s['calls']} קריאות")


def approve(data: dict) -> str | None:
    with LOCK:
        if STATE["running"] or not STATE.get("review"):
            return "אין כתוביות שממתינות לאישור"
        event_dir = EVENTS / STATE["event"]
        rev = STATE.get("revision")
    if rev:  # שינוי בסרטון קיים: התיקונים נכנסים למתכון של הגרסה החדשה (לא לקבצי העבודה של האירוע)
        import subtitles
        v = rev["version"]
        if v.get("subtitles"):
            subtitles.apply_edits(v["subtitles"], data.get("quotes", []))
        for s, t in zip((v.get("cards") or {}).get("slots", []), data.get("cards", [])):
            s["text"] = (t or "").strip()
        if data.get("title") is not None:
            v["job"]["event_title"] = data["title"].strip()
        if data.get("closing") is not None:
            v["job"]["outro_line"] = data["closing"].strip()
        with LOCK:
            STATE.update(running=True, review=None, t_approve=time.time())
            STATE["log"].append("הכתוביות אושרו - ממשיכים לעריכה")
        threading.Thread(target=_revision_render, args=(event_dir, v), daemon=True).start()
        return None
    import subtitles
    saved = subtitles.apply_review(event_dir, data.get("quotes", []))
    import speakers  # השמות שאושרו נזכרים לקליפ הזה - בהרצה הבאה לא ינוחשו שוב
    speakers.confirm(event_dir, saved["quotes"])
    import cards
    cards.apply_review(event_dir, data.get("cards", []))
    if data.get("title") is not None:  # כותרת הפתיחה ומשפט הסיום שאושרו נשמרים בהגדרות האירוע
        j = Job.load(event_dir / "job.json")
        j.event_title = data["title"].strip()
        if data.get("closing") is not None:
            j.outro_line = data["closing"].strip()
        j.save(event_dir / "job.json")
    job = Job.load(event_dir / "job.json")
    with LOCK:
        STATE.update(running=True, review=None, t_approve=time.time())
        STATE["log"].append("הכתוביות אושרו - ממשיכים לעריכה")
    threading.Thread(target=render_after_review, args=(event_dir, job), daemon=True).start()
    return None


def _must_include(event_dir: Path, items: list) -> list[dict]:
    """חומר שהמשתמש סימן כחובה: רק קבצים שבאמת קיימים בתיקיות האירוע, וטווח זמן תקין."""
    out = []
    for it in items:
        f = str(it.get("file", ""))
        folder, _, name = f.partition("/")
        if folder not in ("raw", "photos") or not (event_dir / folder / Path(name).name).is_file():
            continue
        s, e = it.get("start"), it.get("end")
        try:
            s = float(s) if s not in (None, "") else None
            e = float(e) if e not in (None, "") else None
        except (TypeError, ValueError):
            s = e = None
        if s is not None and e is not None and e <= s:
            raise ValueError(f"בקטע מ-{f}: זמן הסיום צריך להיות אחרי זמן ההתחלה")
        out.append({"file": f"{folder}/{Path(name).name}", "start": s, "end": e})
    return out


BUILD = str(int(time.time()))  # מזהה הפעלה: דף ישן (מלפני הפעלה מחדש) לא ישלח בקשות


def start(data: dict) -> str | None:
    import revise
    with LOCK:
        if STATE["running"]:
            return "הסוכן כבר עובד על סרטון. חכו שיסיים."
    event_dir = EVENTS / data.get("event", "")
    if not data.get("event") or not event_dir.is_dir():
        return "לא נבחר אירוע"
    # חומר לא מסודר (תיקיות, ZIP מהדרייב) ממוין בתחילת ההרצה עצמה; כאן רק מוודאים שיש בכלל סרטונים
    has_video = any(p.suffix.lower() in VIDEO_EXT or p.suffix.lower() == ".zip"
                    for p in event_dir.rglob("*") if p.is_file() and p.relative_to(event_dir).parts[0] not in ("work", "output"))
    if not has_video:
        return "לא נמצאו סרטונים באירוע"
    if not data.get("logos"):
        return "צריך לבחור לפחות לוגו אחד"
    music_file = ""
    if data.get("music_mode") == "file":
        if not data.get("music_file"):
            return "נבחר 'קובץ מוזיקה' אבל לא נבחר קובץ"
        music_file = f"music/{data['music_file']}"
    try:
        job = Job(
            event_title=data.get("event_title", "").strip(),
            event_date=data.get("event_date") or event_dir.name,
            style=data.get("style", "promo"),
            target_seconds=int(data.get("target_seconds") or 75),
            subtitle_language=data.get("subtitle_language", "en"),
            event_notes=data.get("event_notes", "").strip(),
            logos=data["logos"],
            music_mode=data.get("music_mode", "ai"),
            music_file=music_file,
            music_style=data.get("music_style", "").strip(),
            watermark=bool(data.get("watermark", True)),
            watermark_position=data.get("watermark_position", "top-right"),
            speed="fast" if data.get("speed") == "fast" else "economy",
            must_include=_must_include(event_dir, data.get("must_include") or []),
            date_line=str(data.get("date_line") or "").strip(),
            date_mode="add" if data.get("date_mode") == "add" else "replace",
            intro_items=revise.clean_intro(data.get("intro_items")),
        )
        date.fromisoformat(job.event_date)
        forced_s = sum((m["end"] - (m["start"] or 0)) if m["end"] is not None else 4.0
                       for m in job.must_include if m["file"].startswith("raw/")) \
            + 3.0 * sum(m["file"].startswith("photos/") for m in job.must_include)
        if forced_s > job.target_seconds * 0.75:
            return (f"החומר שסומן כחובה ארוך מדי לסרטון של {job.target_seconds} שניות "
                    f"(בערך {forced_s:.0f} שניות). קצרו את הקטעים, הסירו חלק, או הגדילו את אורך הסרטון.")
        job.save(event_dir / "job.json")
    except ValueError as e:
        return f"פרט לא תקין: {e}"
    import estimate
    try:
        est = estimate.estimate(event_dir, job.speed)
    except Exception:
        est = {"new_material": True}
    with LOCK:
        STATE.update(running=True, log=[], result=None, error=None, review=None, event=event_dir.name,
                     summary=None, estimate=est, t_start=time.time(), t_review=None, t_approve=None,
                     speed=job.speed, revision=None)
    threading.Thread(target=pipeline, args=(event_dir, job), daemon=True).start()
    return None


# ---------- שינוי בסרטון קיים ----------

def revise_start(data: dict) -> str | None:
    """data: event, name (הסרטון), ops (רשימת שינויים), review (לפתוח את הטקסטים לבדיקה), remember (כללים)."""
    with LOCK:
        if STATE["running"]:
            return "הסוכן כבר עובד על סרטון. חכו שיסיים."
    event_dir = EVENTS / Path(data.get("event", "")).name
    import promo
    v = promo.load_version(event_dir, Path(data.get("name", "")).name) if event_dir.is_dir() else None
    if not v:
        return "לסרטון הזה לא נשמרו פרטי עריכה (סרטונים שנוצרו לפני העדכון). צרו אותו מחדש מהטופס."
    import revise
    import rules
    ops = [o for o in (data.get("ops") or []) if isinstance(o, dict)]
    for o in ops:
        if o.get("op") == "remember" and str(o.get("text", "")).strip():
            rules.add(str(o["text"]))
    ops = [o for o in ops if o.get("op") != "remember"]
    if not ops and not data.get("review"):
        return "לא נבחר שום שינוי"
    lib = {l["file"] for l in logos()}
    for o in ops:
        if o.get("op") == "logos":
            o["logos"] = [f for f in o.get("logos") or [] if f in lib]
            if not o["logos"]:
                return "צריך לבחור לפחות לוגו אחד"
    with LOCK:
        STATE.update(running=True, log=[], result=None, error=None, review=None, event=event_dir.name,
                     summary=None, estimate={"revision": True}, t_start=time.time(), t_review=None,
                     t_approve=None, speed="fast", revision=None)
    threading.Thread(target=_revision, args=(event_dir, v, ops, bool(data.get("review"))), daemon=True).start()
    return None


def _revision(event_dir: Path, v: dict, ops: list[dict], review: bool) -> None:
    orig = sys.__stdout__
    try:
        import revise
        import rules
        import usage
        usage.reset()
        log(f"שינוי בסרטון {v['name']}")
        v, need_translate = revise.apply(event_dir, v, ops)
        v["name"] = v.get("name")
        lang = v["job"]["subtitle_language"]
        if lang != "none" and not v.get("subtitles"):  # לא היו כתוביות בכלל - מכינים מההתחלה
            log("  מכין כתוביות לציטוטים (תמלול ותרגום)")
            import subtitles
            import speakers
            j = Job(**v["job"])
            data = subtitles.draft(event_dir, j, v["seq"], log=log)
            known = speakers.identify(event_dir, j, log=log)
            for q in data["quotes"]:
                s = known.get(q["clip"])
                if s and s.get("name"):
                    q["speaker_name"], q["speaker_title"] = s["name"], s.get("title", "")
            v["subtitles"] = data
            review = True
        elif need_translate:
            log(f"  מתרגם את כל הטקסטים בסרטון ל{SUBTITLE_LANGUAGES[lang][0]} (קריאה אחת)")
            v = revise.translate(v, rules.text())
            review = True
        if review and lang != "none" and v.get("subtitles"):
            _revision_review(event_dir, v)
            return
        _revision_render(event_dir, v, inner=True)
    except Exception as e:
        traceback.print_exc(file=orig)
        with LOCK:
            STATE["error"] = str(e) or e.__class__.__name__
            STATE["running"] = False


def _revision_review(event_dir: Path, v: dict) -> None:
    """מסך הבדיקה הרגיל, על הטקסטים של הגרסה החדשה (עם קטע תצוגה לכל ציטוט)."""
    import cards
    import subtitles
    out_dir = event_dir / "work" / "subtitles"
    out_dir.mkdir(parents=True, exist_ok=True)
    subs = v["subtitles"]
    for k, q in enumerate(subs["quotes"]):
        s = v["seq"][q["index"]]
        q["preview"] = f"rev_quote_{k}.mp4"
        subtitles._preview(event_dir / "raw" / s["clip"], s["start"], s["dur"], out_dir / q["preview"])
        q.setdefault("confidence", "high")
        q["speaker_confirmed"] = True
    sl = cards.slots(v["seq"])
    data = {**subs, "key": f"rev-{time.time()}", "people": [],
            "cards": [{**s, "text": d.get("text", "")} for s, d in zip(sl, (v.get("cards") or {}).get("slots", []))],
            "title": v["job"]["event_title"], "closing": v["job"]["outro_line"]}
    with LOCK:
        STATE["review"] = data
        STATE["revision"] = {"version": v}
        STATE["t_review"] = time.time()
        STATE["running"] = False
    log("הטקסטים מוכנים לבדיקה - גללו למטה, בדקו, תקנו ואשרו")


def _revision_render(event_dir: Path, v: dict, inner: bool = False) -> None:
    orig = sys.__stdout__
    try:
        import promo
        import revise
        stage("עריכה")
        log("עורך את הגרסה המתוקנת (אותם שוטים - רק מה שהשתנה)")
        base = Path(v["name"]).stem.split("_תיקון")[0]
        k = 1
        while (event_dir / "output" / f"{base}_תיקון{k}.mp4").exists():
            k += 1
        name = f"{base}_תיקון{k}.mp4"
        Job(**v["job"]).validate()
        out = promo.render(event_dir, name, version=v)
        credit = revise.music_credit(v.get("bed"))
        if credit:
            (event_dir / "output" / "קרדיט מוזיקה.txt").write_text(
                "בפרסום הסרטון יש לכתוב בתיאור את השורה הבאה (תנאי הרישיון של המוזיקה):\n\n" + credit + "\n",
                encoding="utf-8")
        with LOCK:
            STATE["result"] = str(out)
            STATE["revision"] = None
        log(f"הסרטון המתוקן מוכן: {out.name}")
        stage(None)
        log_cost(event_dir, "שינוי בסרטון")
        _finish_summary(event_dir, record=False)
    except Exception as e:
        traceback.print_exc(file=orig)
        with LOCK:
            STATE["error"] = str(e) or e.__class__.__name__
    finally:
        with LOCK:
            STATE["running"] = False


def new_event(day: str) -> str | None:
    try:
        date.fromisoformat(day)
    except ValueError:
        return "תאריך לא תקין"
    d = EVENTS / day
    for sub in ("raw", "photos", "music", "output"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    os.startfile(d)  # אפשר להעתיק לכאן הכול (גם ZIP מהדרייב) - הסוכן ממיין לבד
    return None


# ---------- שרת ----------

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _stream(self, f: Path) -> None:
        size = f.stat().st_size
        rng = self.headers.get("Range", "")
        start, end = 0, size - 1
        if rng.startswith("bytes="):
            a, _, b = rng[6:].split(",")[0].partition("-")
            if a:
                start = int(a)
                end = int(b) if b else size - 1
            elif b:
                start = max(0, size - int(b))
        end = min(end, start + (8 << 20) - 1, size - 1)  # עד 8MB בכל בקשה
        self.send_response(206 if rng else 200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if rng:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        try:
            with open(f, "rb") as fh:
                fh.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = fh.read(min(left, 1 << 20))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (ConnectionError, OSError):
            pass  # הדפדפן ביטל את הבקשה (דילוג בסרטון) - רגיל

    def do_GET(self):
        path = urllib.parse.unquote(urllib.parse.urlparse(self.path).path)
        if path == "/":
            html = (AGENT / "app.html").read_text(encoding="utf-8").replace("__BUILD__", BUILD)
            self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/api/state":
            self._json({"events": events(), "logos": logos(),
                        "languages": {k: v[0] for k, v in SUBTITLE_LANGUAGES.items()},
                        "today": date.today().isoformat()})
        elif path == "/api/estimate":
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            ev = EVENTS / Path((q.get("event") or [""])[0]).name
            if ev.is_dir() and ev != EVENTS:
                import estimate
                try:
                    self._json({"ok": True, **estimate.estimate(ev, (q.get("speed") or ["economy"])[0])})
                except Exception as e:
                    self._json({"ok": False, "error": str(e)})
            else:
                self._json({"ok": False})
        elif path == "/api/status":
            with LOCK:
                self._json({**STATE, "log": STATE["log"][-300:]})
        elif path.startswith("/preview/"):
            # /preview/<אירוע>/<קובץ> - קטע תצוגה של ציטוט, לבדיקת הכתוביות
            parts = path.split("/")
            f = EVENTS / Path(parts[2]).name / "work" / "subtitles" / Path(parts[-1]).name
            if len(parts) == 4 and f.is_file() and f.suffix == ".mp4":
                self._send(200, f.read_bytes(), "video/mp4")
            else:
                self._send(404, b"", "text/plain")
        elif path == "/api/version":
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            ev = EVENTS / Path((q.get("event") or [""])[0]).name
            import promo
            import revise
            v = promo.load_version(ev, Path((q.get("name") or [""])[0]).name) if ev.is_dir() and ev != EVENTS else None
            if v:
                self._json({"ok": True, "desc": revise.describe(ev, v), "music": revise.music_options(ev)})
            else:
                self._json({"ok": False, "error": "לסרטון הזה לא נשמרו פרטי עריכה"})
        elif path == "/api/rules":
            import rules
            self._json({"rules": rules.load()})
        elif path == "/thumb":
            # תמונה קטנה של תמונה / פריים מסרטון, לבחירת "חובה לכלול" (נשמרת ב-work/thumbs)
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            f = _event_file((q.get("event") or [""])[0], (q.get("f") or [""])[0])
            try:
                self._send(200, _thumb(f, float((q.get("t") or ["0"])[0] or 0)), "image/jpeg") if f \
                    else self._send(404, b"", "text/plain")
            except Exception:
                self._send(404, b"", "text/plain")
        elif path == "/media":
            # הסרטון עצמו לצפייה בדפדפן (בקטעים, כדי שאפשר לדלג בלי לטעון קובץ ענק)
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            f = _event_file((q.get("event") or [""])[0], (q.get("f") or [""])[0])
            if f and f.suffix.lower() in VIDEO_EXT:
                self._stream(f)
            else:
                self._send(404, b"", "text/plain")
        elif path.startswith("/logo/"):
            f = LOGO_LIB / Path(path[6:]).name
            if f.is_file():
                self._send(200, f.read_bytes(), "image/png")
            else:
                self._send(404, b"", "text/plain")
        else:
            self._send(404, b"", "text/plain")

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        data = json.loads(self.rfile.read(n) or b"{}")
        if self.headers.get("X-Build") != BUILD:  # דף שנפתח לפני הפעלה מחדש - עלול לשלוח בחירות חסרות
            self._json({"ok": False, "error": "הסוכן עודכן מאז שהדף נפתח. רעננו את הדף (F5) ונסו שוב."})
            return
        if self.path == "/api/run":
            err = start(data)
            self._json({"ok": err is None, "error": err})
        elif self.path == "/api/approve":
            err = approve(data)
            self._json({"ok": err is None, "error": err})
        elif self.path == "/api/new_event":
            err = new_event(data.get("date", ""))
            self._json({"ok": err is None, "error": err})
        elif self.path == "/api/revise":
            err = revise_start(data)
            self._json({"ok": err is None, "error": err})
        elif self.path == "/api/revise/understand":
            # בקשה במילים -> רשימת שינויים (קריאה קטנה אחת ל-Claude); לא מבצע כלום עד שהמשתמש מאשר
            with LOCK:
                busy = STATE["running"]
            ev = EVENTS / Path(data.get("event", "")).name
            import promo
            v = promo.load_version(ev, Path(data.get("name", "")).name) if ev.is_dir() and ev != EVENTS else None
            if busy:
                self._json({"ok": False, "error": "הסוכן עובד כרגע - אפשר לנסות אחרי שיסיים"})
            elif not v or not str(data.get("text", "")).strip():
                self._json({"ok": False, "error": "כתבו מה לשנות"})
            else:
                import revise
                import usage
                before = usage.summary()["usd"]
                try:
                    out = revise.understand(ev, v, str(data["text"])[:4000], [l["file"] for l in logos()])
                    usd = usage.summary()["usd"] - before
                    self._json({"ok": True, **out, "ils": round(usd * 3.45, 2)})
                except Exception as e:
                    self._json({"ok": False, "error": str(e)})
        elif self.path == "/api/rules":
            import rules
            self._json({"ok": True, "rules": rules.save(data.get("rules") or [])})
        elif self.path == "/api/sort":
            # מיון חומר שהועתק (ZIP וכו') כבר עכשיו, כדי שאפשר יהיה לבחור ממנו "חובה לכלול"
            ev = EVENTS / Path(data.get("event", "")).name
            with LOCK:
                busy = STATE["running"]
            if busy:
                self._json({"ok": False, "error": "הסוכן עובד כרגע - אפשר למיין אחרי שיסיים"})
            elif not ev.is_dir() or ev == EVENTS:
                self._json({"ok": False, "error": "האירוע לא נמצא"})
            else:
                import intake
                lines = []
                try:
                    counts = intake.sort_event(ev, log=lines.append)
                    self._json({"ok": True, "counts": counts, "log": lines})
                except Exception as e:
                    self._json({"ok": False, "error": str(e)})
        elif self.path == "/api/open":
            # פתיחת תיקייה או סרטון ב-Windows (רק בתוך תיקיית האירועים / הלוגואים)
            what = data.get("what")
            ev = EVENTS / Path(data.get("event", "")).name
            if what == "logos":
                target = LOGO_SRC
                target.mkdir(parents=True, exist_ok=True)
            elif what == "library":
                import library
                target = library.LIBRARY
                target.mkdir(exist_ok=True)
            elif what == "video":
                target = ev / "output" / Path(data.get("file", "")).name
            elif what in ("raw", "photos", "music", "output") and ev.is_dir():
                target = ev / what
                target.mkdir(exist_ok=True)
            else:
                target = ev / "__none__"
            if target.exists():
                os.startfile(target)
            self._json({"ok": target.exists()})
        else:
            self._send(404, b"", "text/plain")


def free_port(preferred: int = 8765) -> int:
    for port in range(preferred, preferred + 50):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("לא נמצא פורט פנוי")


def main() -> None:
    try:
        refresh_logos()
    except Exception as e:
        print(f"אזהרה: עיבוד הלוגואים נכשל: {e}")
    port = free_port()
    url = f"http://127.0.0.1:{port}/"
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Lev Shomea video agent is running: {url}")
    print("Keep this window open while working. Close it to stop the agent.")
    webbrowser.open(url)
    sys.stdout = _Tee(sys.stdout)  # מכאן כל הדפסה של הסוכן (מכל תהליכון) נכנסת גם ליומן בדפדפן
    server.serve_forever()


if __name__ == "__main__":
    main()
