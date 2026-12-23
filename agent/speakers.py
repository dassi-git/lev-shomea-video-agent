"""זיהוי דוברים: מי מדבר בכל קליפ, לפי המלל החופשי - בלי לזהות פנים.

הסימנים שנמסרים ל-Claude לכל קליפ של דובר:
- שעת הצילום (מתוך שם הקובץ) -> סדר הדיבור באירוע ("נאום הפתיחה", "אחריו דיבר...")
- השפה שזוהתה בתמלול (למשל: יידיש / אנגלית)
- מה נאמר בפועל (קטעי תמלול)
- תיאור חזותי כללי מהניתוח (לבוש, תנוחה) - לא זיהוי של אדם
Claude מתאים כל קליפ לשם ולתפקיד מהמלל החופשי, ומסמן ביטחון. המשתמש מאשר במסך הבדיקה.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import truststore

truststore.inject_into_ssl()

import anthropic
from dotenv import load_dotenv

import usage
from job import SUBTITLE_LANGUAGES, Job
from media import list_clips

load_dotenv(Path(__file__).resolve().parent / ".env")

MODEL = "claude-opus-5-5"

SYSTEM = """You match the speakers of an event to the people named in the organizers' notes.
For each speaker clip you get: when it was recorded (clock time), how long it is, which language(s) the speech
recognition detected, short transcript excerpts, and a generic visual note. You do NOT identify people by their
face; use only the order of speaking, the language, the content of what is said, and the notes (for example
"the keynote address was delivered by X", "continuing along these lines, Y spoke", or a speaker's known
community/language such as a Mir maggid shiur for an Anglo audience).

Rules:
- Assign each clip to at most one named speaker, and each named speaker to at most one clip.
- If the notes do not let you decide, leave name and title empty.
- Write name and title in the requested language, in the respectful form the community uses
  (English example: name "HaGaon Rav Dovid Cohen shlit\\"a", title "Rosh Yeshivas Chevron").
- reason_he: one short Hebrew sentence explaining the match.

Reply with only a JSON object:
{"speakers": [{"clip": "<file name>", "name": "", "title": "", "confidence": "high|medium|low", "reason_he": ""}]}"""


def identify(event_dir: Path, job: Job, log=print) -> dict:
    """{clip: {name, title, confidence, reason_he}} - נשמר ב-work/speakers.json."""
    work = event_dir / "work"
    analysis = json.loads((work / "analysis.json").read_text(encoding="utf-8"))
    clips = {c.name: c for c in list_clips(event_dir / "raw")}
    speakers = [c for c in analysis["clips"] if c["kind"] == "speaker"]
    path = work / "speakers.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    confirmed = old.get("confirmed", {})  # שמות שאדם אישר במסך הבדיקה - גוברים תמיד על ניחוש
    if speakers and all(c["file"] in confirmed for c in speakers):
        return _with_confirmed({}, confirmed)
    if not speakers or not job.event_notes.strip():
        return _with_confirmed({}, confirmed)
    key = hashlib.sha256(json.dumps([[c["file"] for c in speakers], job.event_notes,
                                     job.subtitle_language]).encode()).hexdigest()[:16]
    if old.get("key") == key:
        return _with_confirmed(old["speakers"], confirmed)

    lines = []
    for c in sorted(speakers, key=lambda c: c["file"]):
        clip = clips.get(c["file"])
        start = clip.started_at.strftime("%H:%M") if clip and clip.started_at else "unknown"
        langs, excerpts = set(), []
        for f in sorted((work / "quotes").glob(f"{Path(c['file']).stem}_*.json"))[:4]:
            t = json.loads(f.read_text(encoding="utf-8"))
            langs.add(t["auto"]["language"])
            if "yiddish" in t:
                langs.add("yid (forced check)")
            excerpts.append(t["auto"]["text"][:160])
        notes = [m.get("note", "") for m in analysis["moments"] if m["clip"] == c["file"]][:3]
        lines.append(f"- clip {c['file']}: recorded from {start}, {c['duration'] / 60:.0f} minutes; "
                     f"detected languages: {', '.join(sorted(langs)) or 'unknown'}; visual: {'; '.join(notes)}\n"
                     f"  excerpts: " + " | ".join(excerpts))
    req = (f"Language for name/title: {SUBTITLE_LANGUAGES[job.subtitle_language][0]}\n"
           f"Speaker clips:\n" + "\n".join(lines) + f"\n\nOrganizers' notes:\n{job.event_notes}")
    log("  זיהוי הדוברים לפי סדר הדיבור, השפה והמלל החופשי")
    client = anthropic.Anthropic()
    result = {}
    for _ in range(2):
        with client.beta.messages.stream(
            model=MODEL, max_tokens=16000, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            system=SYSTEM, output_config={"effort": "medium"},
            messages=[{"role": "user", "content": req}],
        ) as s:
            resp = s.get_final_message()
        usage.add(resp.usage)
        text = "".join(b.text for b in resp.content if b.type == "text")
        m = re.search(r"\{.*\}", text, re.S)
        try:
            result = {x["clip"]: {k: x.get(k, "") for k in ("name", "title", "confidence", "reason_he")}
                      for x in json.loads(m.group(0))["speakers"] if x.get("clip") in clips}
            break
        except (AttributeError, json.JSONDecodeError, KeyError, TypeError):
            continue
    path.write_text(json.dumps({"key": key, "speakers": result, "confirmed": confirmed},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    return _with_confirmed(result, confirmed)


def _with_confirmed(guess: dict, confirmed: dict) -> dict:
    out = dict(guess)
    for clip, v in confirmed.items():
        out[clip] = {**v, "confidence": "confirmed", "reason_he": "אושר בעבר במסך הבדיקה"}
    return out


def confirm(event_dir: Path, quotes: list[dict]) -> None:
    """שומר את השם והתפקיד שאדם אישר לכל קליפ, כדי שבהרצה הבאה לא ינוחש שוב."""
    path = event_dir / "work" / "speakers.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    conf = data.setdefault("confirmed", {})
    for q in quotes:
        if q.get("clip") and q.get("speaker_name", "").strip():
            conf[q["clip"]] = {"name": q["speaker_name"].strip(), "title": q.get("speaker_title", "").strip()}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def people(known: dict) -> list[dict]:
    """האנשים שזוהו - לבחירה מהירה במסך הבדיקה."""
    seen, out = set(), []
    for v in known.values():
        k = (v.get("name", ""), v.get("title", ""))
        if k[0] and k not in seen:
            seen.add(k)
            out.append({"name": k[0], "title": k[1]})
    return out
