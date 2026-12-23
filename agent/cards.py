"""משפטים על המסך: כמה משפטים קצרים שמספרים את סיפור האירוע, אחד בכל פעם, בזמנים הנכונים.

לדוגמה: "Over 1,000 Bochurim from Chutz La'aretz" בזמן תמונת האולם המלא.
- נכתבים על ידי Claude רק מתוך המלל החופשי של המארגנים (בלי להמציא עובדות או מספרים).
- מופיעים רק ברצפים הקצביים ובתמונות הקהל - לא בפתיח, לא בסגיר ולא בזמן ציטוט (שם יש כתוביות).
- לא מזכירים דובר מסוים (בזמן המשפט מוצגים דוברים שונים לסירוגין).
- המשתמש רואה ומתקן אותם במסך הבדיקה, יחד עם הכתוביות.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import anthropic
from PIL import Image, ImageDraw, ImageFilter

import usage
from job import SUBTITLE_LANGUAGES, Job
from subtitles import _font, _shape

MODEL = "claude-opus-5-5"
W, H = 1920, 1080
CARD_S = 3.4

CARDS_SYSTEM = """You write on-screen text cards for a short promotional recap video of a Torah-observant community
organization's event. The cards appear one at a time over the footage and tell the story of the event to viewers
who watch without sound.

Rules:
- Use only facts stated in the organizers' notes. Never invent numbers, names, places or claims.
- Each card is short and punchy: at most 45 characters, a headline phrase, not a full paragraph.
- Do not mention a specific speaker by name (several speakers alternate on screen while a card is shown).
- Dignified, warm wording; keep established Torah terms as the organizers wrote them.
- Write in the requested language. The first card states what/how big the event was; the last card is the
  takeaway or the feeling people left with. Cards in between add context (when, where, theme).
- If the notes do not support a card for a slot, return "" for it.

Also propose the opening title of the video: the short name of the event, 2 to 6 words, at most 40 characters
(for example "Kinus Chizuk 5787" or "Lev Shomea Kinus Chizuk"). Not a news headline, no numbers of participants,
no date (the date is shown separately).

Also propose a closing line shown under the logo at the very end: a short, memorable tagline drawn only from the
notes, at most 55 characters (for example "Over 1,000 Bochurim. One Kinus. Endless Chizuk."). No speaker names.

Reply with only a JSON object: {"title": "...", "closing": "...", "cards": ["...", "...", ...]} with exactly one card per slot, in order."""


def _starts(seq: list[dict]) -> list[float]:
    starts, offset = [0.0], 0.0
    for i in range(1, len(seq)):
        offset += seq[i - 1]["dur"] - seq[i]["into"]
        starts.append(offset)
    return starts


def slots(seq: list[dict]) -> list[dict]:
    """הזמנים שבהם אפשר להציג משפט: תמונת האולם הפותחת, תחילת כל רצף קצבי, והתמונה הרחבה בסוף."""
    st = _starts(seq)
    out = []
    i = 1
    while i < len(seq) - 1:
        s = seq[i]
        if s["type"] == "quote":
            i += 1
            continue
        j = i  # רצף של קטעים בלי ציטוט
        while j + 1 < len(seq) - 1 and seq[j + 1]["type"] != "quote":
            j += 1
        run_start, run_end = st[i], st[j] + seq[j]["dur"]
        if i == 1:  # תמונת האולם - "חשיפה"
            out.append({"start": st[1] + 0.8, "desc": "wide shot revealing the packed hall",
                        "desc_he": "תמונת האולם המלא (בתחילת הסרטון)"})
            run_start = st[1] + seq[1]["dur"]
        if j == len(seq) - 2:  # התמונה הרחבה האחרונה לפני הסגיר
            fin = st[j]
            if fin - run_start >= CARD_S + 1.5:
                out.append({"start": run_start + 0.6, "desc": "rhythmic cuts between speakers and crowd",
                            "desc_he": "רצף של רבנים וקהל"})
            out.append({"start": fin + 0.4, "desc": "final wide shot of the crowd before the closing logo",
                        "desc_he": "התמונה הרחבה בסוף (לפני הלוגו)"})
        elif run_end - run_start >= CARD_S + 1.5:
            if s.get("bridge"):
                out.append({"start": run_start + 0.6, "desc": "crowd shot between two speakers (the next speaker follows)",
                            "desc_he": "המעבר בין דובר לדובר"})
            else:
                out.append({"start": run_start + 0.6, "desc": "rhythmic cuts between speakers and crowd",
                            "desc_he": "רצף של רבנים וקהל"})
        i = j + 1
    for s in out:
        s["start"] = round(s["start"], 2)
        s["dur"] = CARD_S
    return out


def _key(sl: list[dict], job: Job) -> str:
    import rules
    parts = ["v4", [s["desc"] for s in sl], job.event_notes, job.subtitle_language]
    if rules.key():
        parts.append(rules.key())
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16]


def draft(event_dir: Path, job: Job, seq: list[dict], log=print) -> dict:
    path = event_dir / "work" / "cards.json"
    sl = slots(seq)
    key = _key(sl, job)
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("key") == key:
            return old
    texts, title, closing = [""] * len(sl), "", ""
    if job.event_notes.strip() and job.subtitle_language != "none":
        log("  משפטים על המסך: כותב מתוך המלל החופשי")
        req = (f"Language: {SUBTITLE_LANGUAGES[job.subtitle_language][0]}\n"
               f"Slots (what is on screen while each card shows):\n"
               + "\n".join(f"{k + 1}. {s['desc']}" for k, s in enumerate(sl))
               + f"\n\nOrganizers' notes about the event:\n{job.event_notes}")
        import rules
        req += rules.for_prompt()
        title, closing, texts = _ask(req, len(sl))
    data = {"key": key, "title": title, "closing": closing,
            "slots": [{**s, "text": t} for s, t in zip(sl, texts)], "approved": False}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return data


def _ask(req: str, n: int) -> tuple[str, str, list[str]]:
    client = anthropic.Anthropic()
    for _ in range(2):
        with client.beta.messages.stream(
            model=MODEL, max_tokens=16000, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            system=CARDS_SYSTEM, output_config={"effort": "medium"},
            messages=[{"role": "user", "content": req}],
        ) as s:
            resp = s.get_final_message()
        usage.add(resp.usage)
        text = "".join(b.text for b in resp.content if b.type == "text")
        m = re.search(r"\{.*\}", text, re.S)
        try:
            out = json.loads(m.group(0)) if m else {}
            cards = out.get("cards")
        except (json.JSONDecodeError, AttributeError):
            out, cards = {}, None
        if isinstance(cards, list):
            cards = [str(c).strip() for c in cards][:n]
            title = str(out.get("title", "")).strip()
            if len(title) > 45:  # כותרת ארוכה מדי - מבקשים שוב; בניסיון האחרון מקצרים לפי מילים
                if _ == 0:
                    req += "\n\nYour title was too long. The title must be at most 40 characters."
                    continue
                title = _short(title, 45)
            closing = _short(str(out.get("closing", "")).strip(), 60)
            return title, closing, cards + [""] * (n - len(cards))
    return "", "", [""] * n


def _short(text: str, limit: int) -> str:
    text = text.split(":")[0].strip() if ":" in text else text
    words, out = text.split(), ""
    for w in words:
        if len(f"{out} {w}".strip()) > limit:
            break
        out = f"{out} {w}".strip()
    return out


def apply_review(event_dir: Path, texts: list[str]) -> None:
    path = event_dir / "work" / "cards.json"
    if not path.exists():
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    for s, t in zip(data["slots"], texts):
        s["text"] = (t or "").strip()
    data["approved"] = True
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def load_approved(event_dir: Path, job: Job, seq: list[dict]) -> list[dict]:
    """המשפטים המאושרים, עם הזמנים לפי האורכים האמיתיים של הקטעים."""
    path = event_dir / "work" / "cards.json"
    if job.subtitle_language == "none" or not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    sl = slots(seq)
    if not data.get("approved") or data.get("key") != _key(sl, job):
        return []
    return [{**s, "text": d["text"]} for s, d in zip(sl, data["slots"]) if d["text"]]


# ---------- עיצוב ----------

def card_png(text: str, direction: str, colors: dict, out: Path) -> None:
    """משפט גדול בתחתית-שמאל (או ימין בעברית), עם קו זהב ורקע כהה רך מתחתיו."""
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    # הכהיה רכה של שליש תחתון - הטקסט נקרא גם על קהל בהיר
    grad = Image.new("L", (1, 460))
    for y in range(460):
        grad.putpixel((0, y), int(225 * (y / 459) ** 0.9))
    shade = Image.new("RGBA", (W, 460), (1, 22, 19, 255))
    shade.putalpha(grad.resize((W, 460)))
    img.alpha_composite(shade, (0, H - 460))
    d = ImageDraw.Draw(img)
    font = _font(text, "name", direction, 62)
    lines = _balanced(d, text, font, 1400)
    rtl = direction == "rtl" or bool(re.search(r"[\u0590-\u05FF]", text))
    gold = tuple(int(colors["accent"][i:i + 2], 16) for i in (1, 3, 5)) + (255,)
    y = H - 110 - 78 * len(lines)
    line_x = W - 120 - 90 if rtl else 120
    d.rectangle([line_x, y - 26, line_x + 90, y - 21], fill=gold)
    text_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    td = ImageDraw.Draw(text_layer)
    for line in lines:
        shown = _shape(line)
        w = td.textlength(shown, font=font)
        x = W - 120 - w if rtl else 120
        td.text((x, y), shown, font=font, fill=(255, 255, 255, 255))
        y += 78
    shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    shadow.putalpha(text_layer.getchannel("A").filter(ImageFilter.GaussianBlur(7)).point(lambda v: int(v * 0.9)))
    img.alpha_composite(shadow, (2, 3))
    img.alpha_composite(text_layer)
    img.save(out)


def _balanced(d, text: str, font, max_w: int) -> list[str]:
    """שורה אחת אם נכנס; אחרת שתי שורות באורך דומה (לא מילה בודדת בשורה השנייה)."""
    if d.textlength(text, font=font) <= max_w:
        return [text]
    words = text.split()
    best = min(range(1, len(words)), key=lambda k: max(d.textlength(" ".join(words[:k]), font=font),
                                                       d.textlength(" ".join(words[k:]), font=font)))
    return [" ".join(words[:best]), " ".join(words[best:])]


def overlay(cards: list[dict], direction: str, colors: dict, tmp: Path, first_index: int, total: float,
            v_in: str) -> tuple[list[str], list[str], str]:
    """קלטים ושרשרת פילטרים ל-ffmpeg: כל משפט נכנס בהחלקה קלה למעלה ובעמעום, ויוצא בעמעום."""
    tmp.mkdir(parents=True, exist_ok=True)
    inputs, graph, prev = [], [], v_in
    for k, c in enumerate(cards):
        p = tmp / f"card_{k}.png"
        card_png(c["text"], direction, colors, p)
        idx = first_index + k
        a, b = c["start"], c["start"] + c["dur"]
        inputs += ["-loop", "1", "-t", f"{total:.3f}", "-i", str(p)]
        graph.append(f"[{idx}:v]format=rgba,fade=t=in:st={a:.2f}:d=0.45:alpha=1,"
                     f"fade=t=out:st={b - 0.4:.2f}:d=0.4:alpha=1[c{k}]")
        graph.append(f"{prev}[c{k}]overlay=x=0:y='if(lt(t,{a:.2f}+0.5),18*(1-max(0,t-{a:.2f})/0.5),0)'"
                     f":enable='between(t,{a - 0.05:.2f},{b + 0.05:.2f})'[vc{k}]")
        prev = f"[vc{k}]"
    return inputs, graph, prev

