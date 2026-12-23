"""בחירת ציטוטים לפי תוכן: משפט שלם ובעל משמעות, לא רק רגע "חזק".

1. לכל דובר: חלונות סביב הרגעים הטובים (שכבר עברו בדיקת פנים) -> תמלול עם זמן לכל מילה.
2. Claude קורא את כל התמלולים + המלל החופשי של המארגנים ובוחר קטעים:
   משפט שלם, מובן בפני עצמו, 4-10 שניות, שמעביר את מסר האירוע.
   אם במלל החופשי כתוב "המסר של הכנס הוא..." או "השתמשו בקטע שבו הדובר אומר..." - זה קובע.
3. גבולות הציטוט נחתכים לפי זמני המילים (התחלה וסוף של משפט), ונבדקות שוב הפנים בקטע עצמו.

תוצאה: work/quotes.json - promo.plan משתמש בה (אם אין - חוזר לבחירה לפי עוצמה).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import anthropic

import usage

import vision
from job import Job
from media import frame_at, probe
from subtitles import _cut_audio, _stt

MODEL = "claude-opus-5-5"
WINDOWS_PER_SPEAKER = 6
PAD = 4.0               # שניות לפני ואחרי הרגע - כדי לתפוס את תחילת המשפט וסופו
MIN_S, MAX_S = 3.5, 11.0

SELECT_SYSTEM = """You are the editor of a short promotional recap video for a Torah-observant community organization.
You receive transcripts of candidate passages from the speakers at the event. Each transcript is a list of
numbered words with timestamps; transcripts are automatic and may contain recognition errors (speakers often speak
Yiddish, sometimes mixed with English or Hebrew; a second transcript forced to Yiddish is given when useful).
You also receive the organizers' free-text notes about the event.

Choose spoken quotes for the video. A good quote:
- is a complete sentence or thought: it starts at the beginning of a phrase and ends at its natural end,
  never mid-sentence;
- is understandable on its own, without the surrounding talk;
- carries the event's message, or is warm, inspiring or memorable;
- suits a promotional video that invites people to the next event: prefer positive, uplifting, encouraging
  statements; avoid rebuke, warnings, criticism or talk of punishment and judgment, unless the organizers ask for it;
- is clearly intelligible in the transcript (avoid passages where the transcript is garbled);
- lasts about 4 to 10 seconds.
- ends exactly where the speaker finishes the thought: look at the words right after your range; if the sentence
  clearly continues, extend the range or choose another passage. Never end on a connecting word
  (and, that, where, because, ...) or in the middle of a list.

The organizers' notes take priority: if they state the event's message, prefer quotes that express it; if they
point to a specific passage ("use the part where the rabbi says ..."), find the closest matching passage and
select it even if it is less polished.

Give up to 3 options per speaker, best first, using word index ranges (inclusive) from ONE candidate.
Then choose the final quotes in the order they should appear in the video (the strongest, most message-carrying
quote last), one per speaker when possible.

Reply with only a JSON object:
{"main_message_he": "<the event's message as you understand it, one Hebrew sentence>",
 "options": [{"id": "<option id like A1>", "candidate": "<candidate id>", "from": <first word index>,
              "to": <last word index>, "text": "<the quote, original language>", "quality": <0-10>,
              "why_he": "<one short Hebrew sentence>"}],
 "selected": ["<option id>", ...]}"""


def _windows(event_dir: Path, analysis: dict, per_speaker: int = WINDOWS_PER_SPEAKER, pad: float = PAD) -> list[dict]:
    by_clip: dict[str, list[dict]] = {}
    for m in analysis["moments"]:
        if m["kind"] == "speaker":
            by_clip.setdefault(m["clip"], []).append(m)
    out = []
    for clip, ms in sorted(by_clip.items()):
        dur = probe(event_dir / "raw" / clip).duration
        for m in sorted(ms, key=lambda m: -m["score"])[:per_speaker]:
            a, b = max(0.0, m["start"] - pad), min(dur, m["end"] + pad)
            out.append({"clip": clip, "start": round(a, 2), "end": round(b, 2), "note": m.get("note", ""),
                        "moment": [m["start"], m["end"]]})
    return out


def _transcribe(event_dir: Path, w: dict, cache_dir: Path) -> dict:
    cache = cache_dir / f"{Path(w['clip']).stem}_{w['start']:.2f}_{w['end']:.2f}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    wav = cache_dir / (cache.stem + ".wav")
    _cut_audio(event_dir / "raw" / w["clip"], w["start"], w["end"] - w["start"], wav)
    auto = _stt(wav)
    data = {"auto": auto}
    if auto["language"] not in ("yid", "yi"):
        try:
            data["yiddish"] = _stt(wav, "yid")
        except RuntimeError:
            pass
    wav.unlink(missing_ok=True)
    cache.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def _ask(req: str) -> dict:
    client = anthropic.Anthropic()
    last = ""
    for _ in range(2):
        with client.beta.messages.stream(
            model=MODEL, max_tokens=32000, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            system=SELECT_SYSTEM, output_config={"effort": "medium"},
            messages=[{"role": "user", "content": req}],
        ) as s:
            resp = s.get_final_message()
            usage.add(resp.usage)
        text = "".join(b.text for b in resp.content if b.type == "text")
        m = re.search(r"\{.*\}", text, re.S)
        try:
            out = json.loads(m.group(0)) if m else None
        except json.JSONDecodeError:
            out = None
        if out and isinstance(out.get("options"), list) and isinstance(out.get("selected"), list):
            return out
        last = text[:200]
    raise RuntimeError(f"בחירת הציטוטים לא החזירה תשובה תקינה: {last}")


def n_quotes(target_seconds: int, style: str = "promo") -> int:
    if style == "summary":  # סיכום תוכן: רוב הזמן הוא דברי הרבנים; נמדד: קטע ממוצע כ-11 שניות
        return max(2, round((target_seconds - 20) / 11))
    return 2 if target_seconds <= 100 else 3


SUMMARY_NOTE = (
    "This is a CONTENT SUMMARY video (not a short promo): it presents what each speaker said. Each quote must be "
    "a complete thought of 9 to 16 seconds (never shorter than 7 seconds) - the viewer hears the speaker develop "
    "an idea, while the picture sometimes shows the audience listening. Together the quotes should give a faithful "
    "picture of each talk's main points. Give up to "
    "{opts} options per speaker. Select about {per} quotes per speaker; order the selection by speaker in the order "
    "they spoke, and within a speaker in the order the words were said.\n"
)


def select(event_dir: Path, job: Job, log=print) -> dict:
    work = event_dir / "work"
    cache_dir = work / "quotes"
    cache_dir.mkdir(parents=True, exist_ok=True)
    analysis = json.loads((work / "analysis.json").read_text(encoding="utf-8"))
    summary = job.style == "summary"
    windows = _windows(event_dir, analysis, 10, 6.0) if summary else _windows(event_dir, analysis)
    n = n_quotes(job.target_seconds, job.style)
    forced, must_speakers = _forced(event_dir, job, analysis)
    # קטעים שהמשתמש בחר נכנסים במקום חלק מהציטוטים, כדי שהסרטון לא יתארך
    forced_n = round(sum(q["end"] - q["start"] for q in forced) / 11) if summary else len(forced)
    n_rest = max(0, n - forced_n)
    # תדמית: אותו מפתח כמו קודם (בחירה קיימת לא תיעשה שוב בלי צורך)
    parts = ["v5", "summary", windows, job.event_notes, n] if summary else ["v3", windows, job.event_notes, n]
    if forced or must_speakers:
        parts += ["must", [[q["clip"], q["start"], q["end"]] for q in forced], sorted(must_speakers)]
    import rules
    if rules.key():  # כללים קבועים של הארגון - כשהם משתנים, הבחירה נעשית מחדש
        parts += ["rules", rules.key()]
    key = hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16]
    path = work / "quotes.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("key") == key:
            return old

    speakers = {c: f"Speaker {chr(65 + i)}" for i, c in enumerate(sorted({w["clip"] for w in windows}))}
    req, cands = [], {}
    for i, w in enumerate(windows, start=1):
        log(f"  ציטוטים: תמלול קטע {i} מתוך {len(windows)}")
        t = _transcribe(event_dir, w, cache_dir)
        cid = f"C{i}"
        cands[cid] = {**w, "words": t["auto"]["words"]}
        lines = [f"### Candidate {cid} - {speakers[w['clip']]} ({w['note']})",
                 f"Auto transcript (detected {t['auto']['language']}), words as index|seconds|word:",
                 " ".join(f"{j}|{x['start']:.1f}|{x['text']}" for j, x in enumerate(t["auto"]["words"])) or "(no speech)"]
        if "yiddish" in t:
            lines.append(f"Same audio forced to Yiddish (for meaning only; indexes refer to the auto transcript): {t['yiddish']['text']}")
        req.append("\n".join(lines))
    for q in forced:  # הטקסט של קטע שהמשתמש בחר (לכתוביות ולהקשר)
        t = _transcribe(event_dir, {"clip": q["clip"], "start": q["start"], "end": q["end"]}, cache_dir)
        q["text"] = t["auto"]["text"] if "text" in t["auto"] else " ".join(w["text"] for w in t["auto"]["words"])
    head = (f"Video length: {job.target_seconds} seconds. Number of quotes needed: {max(1, n_rest)}.\n"
            f"Organizers' notes about the event: {job.event_notes or '(none given)'}\n"
            f"{rules.for_prompt()}\n")
    if forced:
        head += ("The organizers already chose these passages; they will be in the video. Do not select words "
                 "from them again, and choose other quotes that complement them:\n" +
                 "\n".join(f"- {speakers.get(q['clip'], q['clip'])}: \"{q['text'][:300]}\"" for q in forced) + "\n\n")
    if must_speakers:
        head += ("The organizers require at least one quote from: " +
                 ", ".join(speakers.get(c, c) for c in sorted(must_speakers)) + ". Include good options from them.\n\n")
    if summary:
        per = -(-max(1, n_rest) // max(1, len(speakers)))
        head = SUMMARY_NOTE.format(opts=per + 2, per=per) + head
    if n_rest or must_speakers:
        log("  ציטוטים: Claude בוחר משפטים שלמים לפי התוכן")
        ans = _ask(head + "\n\n".join(req))
    else:  # כל הציטוטים נבחרו על ידי המשתמש
        ans = {"options": [], "selected": []}

    overlaps = lambda c, o: any(f["clip"] == c["clip"] and _o_span(c, o) and
                                _o_span(c, o)[0] < f["end"] and _o_span(c, o)[1] > f["start"] for f in forced)
    options = {o["id"]: o for o in ans["options"] if o.get("candidate") in cands
               and not overlaps(cands[o["candidate"]], o)}
    order = [options[i] for i in ans["selected"] if i in options]
    order += sorted((o for o in options.values() if o not in order), key=lambda o: -o.get("quality", 0))
    client = anthropic.Anthropic()
    max_s = 18.0 if summary else MAX_S
    # כל האפשרויות נבדקות יחד בבדיקת פנים אחת (חוסך קריאות; אותה בדיקה בדיוק)
    spans = {o["id"]: q for o in order if (q := _span(cands[o["candidate"]], o, max_s))}
    if summary:  # בסיכום תוכן קטעים קצרים (פחות מ-7 שניות) נבחרים רק אם אין מספיק ארוכים
        long_ok = lambda o: o["id"] in spans and spans[o["id"]]["end"] - spans[o["id"]]["start"] >= 7.0
        order = [o for o in order if long_ok(o)] + [o for o in order if not long_ok(o)]
    frames, owners = [], []
    for oid, q in spans.items():
        for f in (0.15, 0.5, 0.85):
            frames.append(frame_at(event_dir / "raw" / q["clip"], q["start"] + f * (q["end"] - q["start"]), 480))
            owners.append(oid)
    ok = vision.check_faces(client, frames) if frames else []
    # רגע קצר של יד מול הפנים - מקובל בציטוט: מספיקים 2 מתוך 3 פריימים
    faces_ok = {oid: sum(v for o2, v in zip(owners, ok) if o2 == oid) >= 2 for oid in spans}
    chosen, used_speakers, tried = list(forced), {q["clip"] for q in forced}, set()
    total = len(forced) + n_rest
    if must_speakers - used_speakers:  # דובר שהמשתמש סימן כחובה - ציטוט אחד שלו קודם לכול
        total = max(total, len(forced) + len(must_speakers - used_speakers))
    # סיבוב 0: דוברים שחייבים להופיע; סיבוב ראשון: דובר אחד לכל ציטוט; סיבוב שני: משלימים אם חסר
    for one_per_speaker in ("must", True, False):
        for o in order:
            if len(chosen) == total:
                break
            c = cands[o["candidate"]]
            if one_per_speaker == "must" and (c["clip"] not in must_speakers or c["clip"] in used_speakers):
                continue
            if o["id"] in tried or (one_per_speaker is True and c["clip"] in used_speakers):
                continue
            tried.add(o["id"])
            q = spans.get(o["id"])
            if q and any(x["clip"] == q["clip"] and x["start"] < q["end"] and x["end"] > q["start"] for x in chosen):
                q = None  # חופף לציטוט שכבר נבחר - אותן מילים לא יישמעו פעמיים
            if q and not faces_ok[o["id"]]:
                log(f"  ציטוט נפסל (הפנים לא גלויות): {o.get('text', '')[:60]}")
                q = None
            if q:
                chosen.append(q)
                used_speakers.add(c["clip"])
    # סדר ההופעה: לפי הסדר ש-Claude קבע
    rank = {o["id"]: k for k, o in enumerate(order)}
    chosen.sort(key=lambda q: rank.get(q["option"], -1))  # קטע שהמשתמש בחר - ראשון
    data = {"key": key, "main_message_he": ans.get("main_message_he", ""), "quotes": chosen}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return data


FORCED_MAX_S = 40.0  # קטע דיבור שהמשתמש בחר: עד 40 שניות


def _forced(event_dir: Path, job: Job, analysis: dict) -> tuple[list[dict], set[str]]:
    """מ"חובה לכלול": קטעי דיבור עם טווח זמן (נכנסים כמו שהם, עם הקול והכתוביות),
    ודוברים שסומנו בלי טווח (מהם חייב להיכנס לפחות ציטוט אחד)."""
    kinds = {c["file"]: c["kind"] for c in analysis.get("clips", [])}
    forced, must = [], set()
    for k, it in enumerate(job.must_include or []):
        folder, _, name = it.get("file", "").partition("/")
        if folder != "raw" or kinds.get(name) != "speaker":
            continue  # תמונות וצילומי קהל - בעריכה (promo.py)
        s, e = it.get("start"), it.get("end")
        if s is None and e is None:
            must.add(name)
            continue
        dur = probe(event_dir / "raw" / name).duration
        s = max(0.0, float(s or 0.0))
        e = min(dur, float(e) if e is not None else s + 12.0, s + FORCED_MAX_S)
        if e - s >= 1.0:
            forced.append({"clip": name, "start": round(s, 2), "end": round(e, 2), "note": "נבחר על ידי המשתמש",
                           "option": f"F{k + 1}", "text": "", "why_he": "קטע שהמשתמש סימן כחובה",
                           "kind": "speaker", "score": 10, "forced": True})
    return forced, must


def _o_span(c: dict, o: dict) -> tuple[float, float] | None:
    """הזמנים (בתוך הסרטון) של אפשרות ש-Claude הציע - לבדיקת חפיפה עם קטע שהמשתמש בחר."""
    try:
        return c["start"] + c["words"][int(o["from"])]["start"], c["start"] + c["words"][int(o["to"])]["end"]
    except (IndexError, ValueError, TypeError, KeyError):
        return None


def _span(c: dict, o: dict, max_s: float = MAX_S) -> dict | None:
    """גבולות הציטוט לפי זמני המילים (תחילת המשפט וסופו)."""
    words = c["words"]
    try:
        i0, i1 = int(o["from"]), int(o["to"])
        a = c["start"] + words[i0]["start"] - 0.25
        # ציטוט חייב להסתיים בסוף משפט: אם המילה האחרונה לא מסתיימת בנקודה/סימן שאלה,
        # חותכים לסוף המשפט השלם האחרון בטווח (אם הוא ארוך מספיק)
        if not re.search(r"[.!?׃]['\"”’]?$", words[i1]["text"].strip()):
            ends = [k for k in range(i0, i1) if re.search(r"[.!?׃]['\"”’]?$", words[k]["text"].strip())
                    and c["start"] + words[k]["end"] + 0.35 - a >= 2.5]
            if ends:
                i1 = ends[-1]
        b = c["start"] + words[i1]["end"] + 0.35
    except (IndexError, ValueError, TypeError, KeyError):
        return None
    if not 2.5 <= b - a <= max_s:
        return None
    if i1 != int(o["to"]):
        o = {**o, "text": " ".join(w["text"] for w in words[i0:i1 + 1])}
    return {"clip": c["clip"], "start": round(a, 2), "end": round(b, 2), "note": c["note"], "option": o["id"],
            "text": o.get("text", ""), "why_he": o.get("why_he", ""), "kind": "speaker", "score": o.get("quality", 0)}
