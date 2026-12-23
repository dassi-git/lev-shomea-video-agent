"""ספריית מוזיקה: תיקייה משותפת לכל האירועים, וה-AI בוחר ממנה את השיר המתאים ביותר.

התיקייה: music_library בתיקיית הפרויקט. מוסיפים שיר = מעתיקים קובץ לתיקייה.
לכל שיר נשמר ב-library.json: קרדיט (חובה ברישיון CC BY), תיאור (אפשר לכתוב/לתקן ידנית),
ומאפיינים שהסוכן מודד בעצמו מהשמע - קצב, אורך, עוצמה לאורך השיר, בהירות הצליל.
Claude לא "שומע" את השיר: הוא בוחר לפי השם, התיאור והמדידות, מול מה שידוע על האירוע.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

import media  # noqa: F401  (ffmpeg ב-PATH)

LIBRARY = Path(__file__).resolve().parent.parent / "music_library"
INDEX = LIBRARY / "library.json"
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}
MODEL = "claude-opus-5-5"

SYSTEM = (
    "You are the music supervisor for short promotional recap videos of a Torah-observant community "
    "organization. Choose the single best instrumental track from the library for this video. "
    "The music should feel dignified, warm and uplifting and match the event's character; avoid tracks "
    "whose name or description suggests something silly, scary, or unsuitable for a Torah event. "
    "Prefer a track at least as long as the video (otherwise it will loop), with steady energy that "
    "carries rhythmic cuts, and that is not too loud and busy under the spoken quotes. "
    "The user's requested style, if given, takes priority. "
    'Reply with only JSON: {"file": "<exact file name>", "reason_he": "<one short Hebrew sentence>"}'
)


def _features(path: Path) -> dict:
    """מדידות מקומיות (בלי עלות): אורך, קצב, עוצמה לאורך השיר (0-9), בהירות."""
    import beats
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "11025", "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    dur = len(x) / 11025
    parts = np.array_split(x, 10)
    rms = np.array([np.sqrt(np.mean(p ** 2)) + 1e-9 for p in parts])
    db = 20 * np.log10(rms)
    arc = "".join(str(int(round(9 * (v - db.min()) / (db.max() - db.min() + 1e-9)))) for v in db)
    spec = np.abs(np.fft.rfft(x[: 11025 * 60]))
    freqs = np.fft.rfftfreq(min(len(x), 11025 * 60), 1 / 11025)
    centroid = float((spec * freqs).sum() / (spec.sum() + 1e-9))
    bpm, _ = beats.detect(path)
    return {"duration_s": round(dur), "bpm": round(bpm), "loudness_db": round(float(db.mean()), 1),
            "energy_arc": arc, "brightness_hz": round(centroid)}


def _guess_credit(path: Path) -> tuple[str, str, str]:
    """מהשם "<שיר> - <יוצר>": כותרת, יוצר, וקרדיט. ליוצר Kevin MacLeod - נוסח הקרדיט של CC BY 4.0."""
    stem = re.sub(r"\s*\(.*?\)\s*", " ", path.stem).strip()
    title, _, artist = stem.partition(" - ")
    title, artist = title.strip(), artist.strip()
    if artist.lower() == "kevin macleod":
        return title, artist, f'Music: "{title}" by Kevin MacLeod (incompetech.com), licensed under CC BY 4.0'
    return title, artist, ""


def refresh(log=print) -> dict:
    """מעדכן את library.json: שירים חדשים נמדדים, שירים שנמחקו יוצאים. תיאורים שנכתבו ידנית נשמרים."""
    LIBRARY.mkdir(exist_ok=True)
    index = json.loads(INDEX.read_text(encoding="utf-8")) if INDEX.exists() else {}
    files = {p.name: p for p in LIBRARY.iterdir() if p.suffix.lower() in AUDIO_EXT}
    for name in list(index):
        if name not in files:
            del index[name]
    for name, p in sorted(files.items()):
        if name in index:
            continue
        log(f"  ספריית מוזיקה: מודד שיר חדש - {name}")
        title, artist, credit = _guess_credit(p)
        index[name] = {"title": title, "artist": artist, "credit": credit, "description": "", **_features(p)}
    INDEX.write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    return index


def choose(work: Path, total: float, quotes: list[tuple[float, float]], event_notes: str,
           user_style: str, shot_notes: list[str], log=print) -> tuple[Path, str] | None:
    """(קובץ, קרדיט) של השיר שנבחר. הבחירה נשמרת ב-work/music_choice.json."""
    index = refresh(log)
    if not index:
        return None
    import rules
    parts = [sorted(index), round(total), event_notes, user_style] + ([rules.key()] if rules.key() else [])
    key = hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16]
    cache = work / "music_choice.json"
    if cache.exists():
        old = json.loads(cache.read_text(encoding="utf-8"))
        if old.get("key") == key and old.get("file") in index:
            log(f"  מוזיקה מהספרייה: {old['file']} - {old.get('reason_he', '')}")
            return LIBRARY / old["file"], index[old["file"]].get("credit", "")
    if len(index) == 1:
        name, reason = next(iter(index)), "השיר היחיד בספרייה"
    else:
        # שיר קצר מהסרטון יחזור על עצמו באמצע - נותנים לבחור רק משירים ארוכים מספיק (אם יש כאלה)
        long_enough = {n: t for n, t in index.items() if t["duration_s"] >= total + 2}
        name, reason = _ask(long_enough or index, total, quotes, event_notes, user_style, shot_notes)
    cache.write_text(json.dumps({"key": key, "file": name, "reason_he": reason}, ensure_ascii=False, indent=1),
                     encoding="utf-8")
    log(f"  מוזיקה מהספרייה: {name} - {reason}")
    return LIBRARY / name, index[name].get("credit", "")


def _ask(index: dict, total, quotes, event_notes, user_style, shot_notes) -> tuple[str, str]:
    import anthropic
    import truststore
    from dotenv import load_dotenv

    import usage
    truststore.inject_into_ssl()
    load_dotenv(Path(__file__).resolve().parent / ".env")
    tracks = "\n".join(
        f"- file: {n} | title: {t['title']} | by: {t['artist'] or 'unknown'} | {t['duration_s']}s | "
        f"{t['bpm']} BPM | loudness {t['loudness_db']} dB | energy over the track (0-9, ten parts): "
        f"{t['energy_arc']} | brightness {t['brightness_hz']} Hz"
        + (f" | description: {t['description']}" if t.get("description") else "")
        for n, t in sorted(index.items()))
    q = ", ".join(f"{a:.0f}-{b:.0f}s" for a, b in quotes)
    req = (f"Video: {total:.0f} seconds; spoken quotes at {q or 'none'}; rhythmic cuts between speakers and a "
           f"packed hall.\nWhat the footage shows: {'; '.join(shot_notes[:10])}\n")
    if event_notes:
        req += f"About the event (from the organizers): {event_notes}\n"
    if user_style:
        req += f"Requested music style (from the user, takes priority): {user_style}\n"
    import rules
    req += rules.for_prompt()
    req += f"\nLibrary:\n{tracks}"
    client = anthropic.Anthropic()
    for _ in range(2):
        with client.beta.messages.stream(
            model=MODEL, max_tokens=16000, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            system=SYSTEM, output_config={"effort": "low"},
            messages=[{"role": "user", "content": req}],
        ) as s:
            resp = s.get_final_message()
        usage.add(resp.usage)
        text = "".join(b.text for b in resp.content if b.type == "text")
        m = re.search(r"\{.*\}", text, re.S)
        try:
            d = json.loads(m.group(0))
            if d.get("file") in index:
                return d["file"], d.get("reason_he", "")
        except (AttributeError, json.JSONDecodeError):
            pass
    best = max(index, key=lambda n: index[n]["duration_s"] >= total)  # גיבוי: שיר ארוך מספיק
    return best, "בחירת גיבוי (התשובה מה-AI לא הייתה תקינה)"
