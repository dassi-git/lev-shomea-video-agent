"""שינוי בסרטון שכבר נוצר - בלי לנתח, לבחור ולערוך הכול מחדש.

כל סרטון נשמר עם "מתכון" (work/versions/<שם>.json): השוטים, הכתוביות המאושרות, המשפטים על המסך, הלוגואים
והמוזיקה. שינוי = עדכון של המתכון ועריכה מחדש לפיו:
- לוגו / לוגו בפינה / כותרת / משפט סיום / מוזיקה / הוצאת ציטוט או תמונה / תיקון טקסט: בלי Claude בכלל.
- שפת כתוביות אחרת: קריאה אחת ל-Claude שמתרגמת את כל הטקסטים (מהדברים המקוריים), ואז מסך בדיקה.
- בקשה במילים: קריאה קטנה אחת ל-Claude שמתרגמת את הבקשה לרשימת שינויים; המשתמש רואה ומאשר לפני הביצוע.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import truststore

truststore.inject_into_ssl()

import anthropic  # noqa: E402

import usage  # noqa: E402
from job import SUBTITLE_LANGUAGES  # noqa: E402

MODEL = "claude-opus-5-5"


# ---------- תיאור הסרטון (לבקשה במילים ולמסך השינויים) ----------

def describe(event_dir: Path, v: dict) -> dict:
    """מה יש בסרטון, בצורה שאפשר להציג ולהפנות אליה: ציטוטים (עם השוטים שבתוכם), משפטים, שוטים נפרדים."""
    pc = event_dir / "work" / "photos.json"
    photos = json.loads(pc.read_text(encoding="utf-8")) if pc.exists() else {}
    subs = {q["index"]: q for q in (v.get("subtitles") or {}).get("quotes", [])}
    must = {m.get("file") for m in v["job"].get("must_include") or []}
    mark = lambda c: f"{c.get('src') or 'raw'}/{c['clip']}" in must  # noqa: E731
    quotes, shots = [], []
    for i, s in enumerate(v["seq"]):
        if s["type"] == "quote":
            q = subs.get(i, {})
            quotes.append({
                "n": len(quotes) + 1, "index": i, "clip": s["clip"], "start": s["start"], "dur": s["dur"],
                "speaker": q.get("speaker_name", ""), "captions": [c["text"] for c in q.get("captions", [])],
                "text": s.get("text", ""), "user_must_include": bool(s.get("forced")),
                "covers": [{"n": k + 1, "src": c.get("src") or "raw", "clip": c["clip"], "start": c["start"],
                            "what": _what(c, photos), "user_must_include": mark(c)}
                           for k, c in enumerate(s.get("covers") or [])],
            })
        elif s["type"] == "move":
            shots.append({"index": i, "src": s.get("src") or "raw", "clip": s["clip"], "start": s["start"],
                          "dur": s["dur"], "what": _what(s, photos), "user_must_include": mark(s) or bool(s.get("forced"))})
    cards = [d.get("text", "") for d in (v.get("cards") or {}).get("slots", [])]
    j = v["job"]
    from datetime import date
    auto = date.fromisoformat(j["event_date"]).strftime("%B %d, %Y").replace(" 0", " ")
    return {"language": j["subtitle_language"], "logos": j["logos"], "watermark": j["watermark"],
            "watermark_position": j["watermark_position"], "title": j["event_title"], "closing": j["outro_line"],
            "auto_date": auto, "date_line": j.get("date_line", ""), "date_mode": j.get("date_mode", "replace"),
            "intro_items": j.get("intro_items") or [],
            "music": Path(v["bed"]).name if v.get("bed") else "", "quotes": quotes, "shots": shots, "cards": cards}


def _what(s: dict, photos: dict) -> str:
    if s.get("src"):
        r = photos.get(s["clip"], {})
        return f"photo ({r.get('shot', '')}): {r.get('note', '')}".strip()
    return f"video of the audience ({s['clip']})"


# ---------- ביצוע השינויים ----------

def apply(event_dir: Path, v: dict, ops: list[dict]) -> tuple[dict, bool]:
    """מחזיר (מתכון חדש, האם צריך תרגום לשפה חדשה)."""
    v = copy.deepcopy(v)
    j = v["job"]
    need_translate = False
    # קודם שינויי טקסט (לפי המספור הנוכחי של הציטוטים), ורק בסוף הוצאות (שמשנות את המספור)
    order = {"remove_quote": 2, "remove_cover": 1, "remove_shot": 2}
    removals = []
    adds = []
    for op in sorted(ops, key=lambda o: order.get(o.get("op"), 0)):
        kind = op.get("op")
        if kind == "logos" and op.get("logos"):
            j["logos"] = [str(x) for x in op["logos"]]
        elif kind == "watermark":
            if "on" in op:
                j["watermark"] = bool(op["on"])
            if op.get("position") in ("top-right", "top-left", "bottom-right", "bottom-left"):
                j["watermark_position"] = op["position"]
        elif kind == "title":
            j["event_title"] = str(op.get("text", "")).strip()
        elif kind == "closing":
            j["outro_line"] = str(op.get("text", "")).strip()
        elif kind == "date":
            j["date_line"] = str(op.get("text", "")).strip()
            j["date_mode"] = "add" if op.get("mode") == "add" else "replace"
        elif kind == "intro":
            j["intro_items"] = clean_intro(op.get("items"))
        elif kind == "language" and op.get("code") in SUBTITLE_LANGUAGES and op["code"] != j["subtitle_language"]:
            old = j["subtitle_language"]
            j["subtitle_language"] = op["code"]
            need_translate = op["code"] != "none" and (old != "none" or not v.get("subtitles"))
            v["translate_from"] = old
        elif kind == "music" and op.get("file"):
            p = _music_path(event_dir, str(op["file"]))
            if p:
                v["bed"] = str(p)
        elif kind == "caption":
            q = _quote(v, op.get("quote"))
            if q is not None and isinstance(op.get("captions"), list):
                import subtitles
                q["captions"] = [{"text": str(c).strip()} for c in op["captions"] if str(c).strip()]
                subtitles.retime(q)
        elif kind == "speaker":
            q = _quote(v, op.get("quote"))
            if q is not None:
                for x in v["subtitles"]["quotes"]:  # השם מופיע על כל הקטעים של אותו דובר
                    if x["clip"] == q["clip"]:
                        x["speaker_name"] = str(op.get("name", x["speaker_name"])).strip()
                        x["speaker_title"] = str(op.get("title", x["speaker_title"])).strip()
        elif kind == "card":
            k = _int(op.get("card"))
            slots = (v.get("cards") or {}).get("slots", [])
            if k and 1 <= k <= len(slots):
                slots[k - 1]["text"] = str(op.get("text", "")).strip()
        elif kind == "remove_cover":
            qi = _quote_index(v, op.get("quote"))
            c = _int(op.get("cover"))
            if qi is not None and c:
                covers = v["seq"][qi].get("covers") or []
                if 1 <= c <= len(covers):
                    covers[c - 1] = None
        elif kind in ("remove_quote", "remove_shot"):
            qi = _quote_index(v, op.get("quote")) if kind == "remove_quote" else _int(op.get("index"))
            if qi is not None and 0 < qi < len(v["seq"]) - 1 and v["seq"][qi]["type"] in ("quote", "move"):
                removals.append(qi)
        elif kind == "add_shot":
            adds.append(op)
    for s in v["seq"]:
        if s.get("covers"):
            s["covers"] = [c for c in s["covers"] if c]
    for i in sorted(set(removals), reverse=True):
        _remove(v, i)
    for op in adds:
        _add_shot(event_dir, v, op)
    return v, need_translate


ADD_PHOTO_S = 3.0
ADD_VIDEO_MAX = 12.0


def _add_shot(event_dir: Path, v: dict, op: dict) -> None:
    """שוט נפרד לפני השוט האחרון, עם מוזיקה בלבד (אף אחד לא מדבר עליו). אורך הסרטון נשמר:
    השוט האחרון מתקצר בהתאם (עד 2.5 שניות)."""
    folder, _, name = str(op.get("file", "")).partition("/")
    name = Path(name).name
    if folder not in ("photos", "raw") or not (event_dir / folder / name).is_file():
        return
    if folder == "photos":
        shot = {"type": "move", "clip": name, "src": "photos", "start": 0.0, "dur": ADD_PHOTO_S}
    else:
        from media import probe
        total = probe(event_dir / "raw" / name).duration
        s = max(0.0, float(op.get("start") or 0.0))
        e = min(total, float(op.get("end") or s + 4.0), s + ADD_VIDEO_MAX)
        if e - s < 1.0:
            return
        shot = {"type": "move", "clip": name, "start": round(s, 2), "dur": round(e - s, 2), "slow": 1.0}
    shot.update(zoom=[1.0, 1.12], focus=[[0.5, 0.48], [0.5, 0.45]], into=0.5, forced=True)
    shot.setdefault("slow", 1.0)
    seq = v["seq"]
    at = len(seq) - 2  # לפני השוט האחרון (שלפני הלוגו)
    old_slots = (v.get("cards") or {}).get("slots", [])
    t_at = sum(s["dur"] - s["into"] for s in seq[1:at]) + seq[0]["dur"] if at > 0 else 0.0
    seq.insert(at, shot)
    final = seq[-2]
    final["dur"] = round(max(2.5, final["dur"] - (shot["dur"] - shot["into"])), 2)
    seq[-2]["into"] = 0.5
    _retime_cards(v, old_slots, t_at, shot["dur"] - shot["into"])


def _retime_cards(v: dict, old_slots: list[dict], at: float, shift: float) -> None:
    """אחרי הוספה/הוצאה של קטע: כל משפט על המסך עובר לחלון הפנוי הקרוב ביותר לזמן שבו הופיע."""
    import cards
    if not old_slots:
        return
    new = cards.slots(v["seq"])
    for s in new:
        s["text"] = ""
    for d in [d for d in old_slots if d.get("text")]:
        t = d["start"] + (shift if d["start"] > at else 0)
        free = [s for s in new if not s["text"]]
        if free:
            min(free, key=lambda s: abs(s["start"] - t))["text"] = d["text"]
    v["cards"]["slots"] = new


def _remove(v: dict, i: int) -> None:
    """מוציא קטע מהרצף: מעדכן את מספור הכתוביות, ומשאיר כל משפט על המסך בזמן הקרוב ביותר למקום הקודם שלו."""
    import cards
    old_slots = (v.get("cards") or {}).get("slots", [])
    removed = v["seq"].pop(i)
    if v.get("subtitles"):
        qs = [q for q in v["subtitles"]["quotes"] if q["index"] != i]
        for q in qs:
            if q["index"] > i:
                q["index"] -= 1
        v["subtitles"]["quotes"] = qs
    if old_slots:
        cut = sum(s["dur"] - s["into"] for s in v["seq"][:i]) if i else 0.0
        _retime_cards(v, old_slots, cut, -(removed["dur"] - removed["into"]))


def _int(x) -> int | None:
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def _quote_index(v: dict, n) -> int | None:
    """מספר הציטוט (1, 2, ...) -> המקום שלו ברצף."""
    n = _int(n)
    idx = [i for i, s in enumerate(v["seq"]) if s["type"] == "quote"]
    return idx[n - 1] if n and 1 <= n <= len(idx) else None


def _quote(v: dict, n) -> dict | None:
    i = _quote_index(v, n)
    if i is None or not v.get("subtitles"):
        return None
    return next((q for q in v["subtitles"]["quotes"] if q["index"] == i), None)


def music_options(event_dir: Path) -> list[str]:
    import library
    exts = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}
    out = []
    if library.LIBRARY.is_dir():
        out += [f"library/{p.name}" for p in sorted(library.LIBRARY.iterdir()) if p.suffix.lower() in exts]
    if (event_dir / "music").is_dir():
        out += [f"music/{p.name}" for p in sorted((event_dir / "music").iterdir()) if p.suffix.lower() in exts]
    return out


def _music_path(event_dir: Path, f: str) -> Path | None:
    import library
    folder, _, name = f.partition("/")
    p = (library.LIBRARY if folder == "library" else event_dir / "music" if folder == "music" else None)
    p = p / Path(name).name if p else None
    return p if p and p.is_file() else None


def music_credit(bed: str | None) -> str:
    import library
    if not bed or Path(bed).parent != library.LIBRARY:
        return ""
    idx = json.loads(library.INDEX.read_text(encoding="utf-8")) if library.INDEX.exists() else {}
    return idx.get(Path(bed).name, {}).get("credit", "")


# ---------- Claude ----------

def _ask(system: str, req: str, check) -> dict:
    client = anthropic.Anthropic()
    last = ""
    for _ in range(2):
        with client.beta.messages.stream(
            model=MODEL, max_tokens=16000, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            system=system, output_config={"effort": "medium"},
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
        if out and check(out):
            return out
        last = text[:200]
    raise RuntimeError(f"Claude לא החזיר תשובה תקינה: {last}")


TRANSLATE_SYSTEM = """You translate all on-screen texts of a finished promotional video of a Torah-observant community
organization into another language. You receive, for every spoken quote, the original words (as transcribed) and the
approved subtitles in the current language; plus the speaker names and titles, the on-screen story cards, the opening
title and the closing line.

Rules:
- Translate the quotes from the original words; use the approved subtitles to understand the intended meaning.
  Never add ideas. Keep the same number of quotes.
- Each quote: 1 to 3 captions, each at most 42 characters, natural phrases.
- Dignified wording; keep established Torah terms in their customary form for the target language
  (Hebrew/Yiddish: the customary Hebrew spelling, e.g. "הגאון רבי ... שליט"א").
- Cards: at most 45 characters each. Keep empty cards empty. Title at most 40 characters, closing at most 55.
- Organization's standing rules, if given, apply too.

Reply with only JSON: {"quotes": [{"n": 1, "captions": ["..."], "speaker_name": "...", "speaker_title": "..."}],
 "cards": ["...", ...], "title": "...", "closing": "..."}"""


def translate(v: dict, rules: str = "") -> dict:
    """כל הטקסטים של הסרטון בשפה החדשה, בקריאה אחת. מחזיר מתכון מעודכן (הכתוביות עוברות לבדיקת המשתמש)."""
    import subtitles
    j = v["job"]
    target, direction = SUBTITLE_LANGUAGES[j["subtitle_language"]]
    src = SUBTITLE_LANGUAGES.get(v.get("translate_from") or "en", ("English",))[0]
    quotes = v["subtitles"]["quotes"]
    cards = [d.get("text", "") for d in (v.get("cards") or {}).get("slots", [])]
    data = {"quotes": [{"n": k + 1, "original": q.get("original") or q.get("transcript", ""),
                        "approved_captions": [c["text"] for c in q["captions"]],
                        "speaker_name": q.get("speaker_name", ""), "speaker_title": q.get("speaker_title", "")}
                       for k, q in enumerate(quotes)],
            "cards": cards, "title": j["event_title"], "closing": j["outro_line"]}
    req = (f"Translate from {src} into {target}.\n" + (f"Organization's standing rules:\n{rules}\n" if rules else "")
           + json.dumps(data, ensure_ascii=False, indent=1))
    out = _ask(TRANSLATE_SYSTEM, req, lambda o: isinstance(o.get("quotes"), list) and len(o["quotes"]) == len(quotes))
    v = copy.deepcopy(v)
    for q, t in zip(v["subtitles"]["quotes"], out["quotes"]):
        q["captions"] = [{"text": str(c).strip()} for c in t.get("captions", []) if str(c).strip()][:4]
        q["speaker_name"] = str(t.get("speaker_name", "")).strip()
        q["speaker_title"] = str(t.get("speaker_title", "")).strip()
        q["note_he"] = ""
        subtitles.retime(q)
    v["subtitles"].update(language=j["subtitle_language"], direction=direction)
    new_cards = list(out.get("cards") or [])
    for d, t in zip((v.get("cards") or {}).get("slots", []), new_cards + [""] * len(cards)):
        d["text"] = str(t).strip() if d.get("text") else ""
    nj = v["job"]  # של העותק החדש (j שייך למתכון הקודם)
    nj["event_title"] = str(out.get("title", nj["event_title"])).strip()
    nj["outro_line"] = str(out.get("closing", nj["outro_line"])).strip()
    return v


def clean_intro(items) -> list[dict]:
    """פריטי מסך הפתיחה: עד 3 בשורה, ועוד אחד לכל היותר מעליהם ("top")."""
    out, row, top = [], 0, 0
    for it in items or []:
        if not isinstance(it, dict):
            continue
        if it.get("logo"):
            x = {"logo": Path(str(it["logo"])).name}
        elif str(it.get("text", "")).strip():
            x = {"text": str(it["text"]).strip()[:40]}
        else:
            continue
        if it.get("top") and top < 1:
            x["top"], top = True, top + 1
        elif row < 3:
            row += 1
        else:
            continue
        out.append(x)
    return out


UNDERSTAND_SYSTEM = """You help a non-technical user change a video that was already made. The user writes in
Hebrew what to change. You get a description of the current video and the available options, and you convert the
request into a list of operations. Only use these operations:

{"op":"logos","logos":[<logo files, in order; the first is in the opening>]}   (logos in the corner and the ending)
{"op":"intro","items":[{"logo":"<logo file>"} | {"text":"..."}, ...]}
                                                     (the opening screen: up to 3 items side by side, listed from
                                                      RIGHT to LEFT as seen on screen, with a thin gold line between
                                                      them; a text item is shown as large text in place of a logo.
                                                      One more item may be marked "top":true - it is shown alone,
                                                      centered, ABOVE the row (e.g. a wide logo above two items).
                                                      items [] = the default (first logo alone in the center).
                                                      Look at the logo images to know what each logo shows.)
{"op":"watermark","on":true|false,"position":"top-right|top-left|bottom-right|bottom-left"}
{"op":"language","code":"en|he|yi|none"}            (subtitle language for quotes, cards, title and closing)
{"op":"title","text":"..."}                          (opening title)
{"op":"closing","text":"..."}                        (closing line under the logo)
{"op":"date","text":"...","mode":"replace|add"}      (the date line under the opening title: "replace" = the text
                                                      instead of the automatic date (auto_date); "add" = an extra
                                                      line under it; text "" = back to the automatic date only.
                                                      Hebrew text, e.g. a Hebrew date, is displayed correctly.
                                                      Copy the user's wording exactly.)
{"op":"music","file":"<one of the music options>"}
{"op":"caption","quote":<n>,"captions":["...","..."]} (replace the subtitles of quote n; max 42 chars each)
{"op":"speaker","quote":<n>,"name":"...","title":"..."} (speaker name/title shown on quote n's speaker)
{"op":"card","card":<n>,"text":"..."}                (on-screen story card n; "" removes it)
{"op":"remove_cover","quote":<n>,"cover":<k>}        (remove audience shot k shown inside quote n; the speaker is shown instead)
{"op":"remove_quote","quote":<n>}                    (the video becomes shorter)
{"op":"remove_shot","index":<shot index>}            (remove a separate shot; the video becomes shorter)
{"op":"add_shot","file":"photos/<name>"|"raw/<name>","start":<sec, video only>,"end":<sec, video only>}
                                                     (a separate shot just before the ending, music only - nobody
                                                      speaks over it. To MOVE a photo that is now inside a quote to
                                                      the end: remove_cover + add_shot with the same file.)
{"op":"remember","text":"<a general rule in Hebrew for all future videos>"}

- Use "remember" only when the user asks to remember / always / from now on, or clearly states a general
  preference for future videos. Rules can only guide CHOICES (which quotes, photos, music, wording of texts);
  if the user wants a technical change to how videos are built (lengths, effects, new features), do not create a
  rule - explain in cannot_he that this needs the developer.
- If something cannot be done with these operations (for example adding new footage, changing camera angles,
  re-choosing all quotes, footage that is not in the event folders), say so in cannot_he and suggest creating a new video from the form.
- "user_must_include": true marks material the user chose in the form as "must include" - when the user refers to
  "the photo/video I chose / marked", it means those.
- If the request is ambiguous (which photo?), pick the most likely match from the descriptions and say so.

Reply with only JSON: {"understood_he": ["<one short Hebrew line per change>"], "ops": [...], "cannot_he": ""}"""


def _logo_images(event_dir: Path, logos: list[str]) -> list[dict]:
    """הלוגואים עצמם כתמונות קטנות - כדי ש-Claude ידע מה כתוב בכל לוגו (השם של הקובץ לא תמיד אומר)."""
    import base64
    import io
    from PIL import Image
    lib = event_dir.parent.parent / "brand" / "logos" / "ready"
    out = []
    for f in logos:
        p = lib / f
        if not p.exists():
            continue
        im = Image.open(p).convert("RGBA")
        im.thumbnail((400, 220))
        bg = Image.new("RGB", (im.width + 40, im.height + 40), (240, 240, 240))
        bg.paste(im, (20, 20), im)
        buf = io.BytesIO()
        bg.save(buf, "JPEG", quality=85)
        out += [{"type": "text", "text": f"Logo file: {f}"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                             "data": base64.standard_b64encode(buf.getvalue()).decode()}}]
    return out


def understand(event_dir: Path, v: dict, text: str, logos: list[str]) -> dict:
    d = describe(event_dir, v)
    req = (f"Current video:\n{json.dumps(d, ensure_ascii=False, indent=1)}\n\n"
           f"Available logos: {json.dumps(logos, ensure_ascii=False)} (images below)\n"
           f"Music options: {json.dumps(music_options(event_dir), ensure_ascii=False)}\n"
           f"Subtitle languages: {json.dumps({k: x[0] for k, x in SUBTITLE_LANGUAGES.items()}, ensure_ascii=False)}\n\n"
           f"The user's request (Hebrew):\n{text}")
    content = _logo_images(event_dir, logos) + [{"type": "text", "text": req}]
    out = _ask(UNDERSTAND_SYSTEM, content, lambda o: isinstance(o.get("ops"), list))
    out["understood_he"] = [str(x) for x in (out.get("understood_he") or [])]
    out["cannot_he"] = str(out.get("cannot_he") or "")
    return out
