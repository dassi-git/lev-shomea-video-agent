"""כתוביות לציטוטים בסרטון + שם הדובר על המסך (lower third).

שלבים:
1. draft()  - לכל ציטוט: תמלול (ElevenLabs Scribe), ו-Claude מתרגם לשפת הכתוביות שנבחרה,
              בעזרת המלל החופשי על האירוע. נוצר גם קטע תצוגה קצר לכל ציטוט.
              התוצאה נשמרת ב-work/subtitles.json, עם approved=false.
2. המשתמש בודק ומתקן בטופס (שורה = כתובית אחת על המסך), ממלא שם ותפקיד של הדובר, ומאשר.
3. burn()   - צריבת הכתוביות ושם הדובר על קטע הציטוט, בזמן הרינדור.

כלל: לא ממציאים תוכן. אם התמלול לא ברור, Claude מסמן ביטחון נמוך והמשתמש מתקן.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import truststore

truststore.inject_into_ssl()

import anthropic

import usage
import requests
from bidi import get_display
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import media  # noqa: F401  (מוסיף את ffmpeg ל-PATH)
from job import SUBTITLE_LANGUAGES, Job

load_dotenv(Path(__file__).resolve().parent / ".env")

STT_URL = "https://api.elevenlabs.io/v1/speech-to-text"
STT_MODEL = "scribe_v3"
MODEL = "claude-opus-5-5"
W, H = 1920, 1080
FONTS = {
    "ltr": {"cap": "C:/Windows/Fonts/seguisb.ttf", "name": "C:/Windows/Fonts/georgiab.ttf", "title": "C:/Windows/Fonts/georgia.ttf"},
    "rtl": {"cap": "C:/Windows/Fonts/arialbd.ttf", "name": "C:/Windows/Fonts/arialbd.ttf", "title": "C:/Windows/Fonts/arial.ttf"},
}
MAX_CAPTION_CHARS = 42

TRANSLATE_SYSTEM = """You subtitle short spoken quotes for promotional videos of a Torah-observant community organization.
Speakers are rabbis and community figures; they often speak Yiddish, sometimes mixed with English or Hebrew.
You receive automatic speech-to-text transcripts of one short quote (they can contain recognition errors),
the organizers' free-text notes about the event, and a visual description of the speaker.

Rules:
- Translate only what was actually said. Never add ideas, never invent a quote. If parts are unintelligible,
  translate what is clear and lower the confidence.
- Dignified, respectful wording. Keep established Torah terms in their customary form for the target language
  (in English: Hashem, Torah, mitzvah, Yidden, chizuk ...).
- Split the translation into 1 to 3 on-screen captions, each at most 42 characters, each a natural phrase.
- speaker_name / speaker_title: fill only if the organizers' notes clearly identify this speaker; otherwise "".
  Write them in the target language.
- note_he: one short sentence in Hebrew for the human reviewer about what is uncertain in the transcription or translation (or "" if all clear). Do not comment on who the speaker is (that is decided separately).

Reply with only a JSON object:
{"original": "<best reading of what was said, original language>",
 "captions": ["...", "..."],
 "speaker_name": "", "speaker_title": "",
 "confidence": "high" | "medium" | "low",
 "note_he": ""}"""


# ---------- תמלול ותרגום ----------

def _cut_audio(src: Path, start: float, dur: float, out: Path) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(src),
                    "-vn", "-ac", "1", "-ar", "16000", "-af", "highpass=f=80,afftdn=nr=12", str(out)], check=True)


def _stt(wav: Path, language: str | None = None) -> dict:
    key = os.environ.get("ELEVENLABS_API_KEY")
    if not key:
        raise RuntimeError("ELEVENLABS_API_KEY חסר בקובץ .env")
    data = {"model_id": STT_MODEL, "timestamps_granularity": "word"}
    if language:
        data["language_code"] = language
    with wav.open("rb") as f:
        r = requests.post(STT_URL, headers={"xi-api-key": key}, data=data,
                          files={"file": (wav.name, f, "audio/wav")}, timeout=300)
    if r.status_code == 418 and "netfree" in r.text.lower():
        raise RuntimeError("נטפרי חסם את שירות התמלול (api.elevenlabs.io/v1/speech-to-text)")
    if not r.ok:
        raise RuntimeError(f"התמלול נכשל: {r.status_code} {r.text[:200]}")
    body = r.json()
    words = [{"text": w["text"], "start": w["start"], "end": w["end"]}
             for w in body.get("words", []) if w.get("type") == "word"]
    return {"language": body.get("language_code"), "text": body.get("text", "").strip(), "words": words}


def _translate(transcripts: list[dict], target: str, notes: str, look: str) -> dict:
    req = f"Target subtitle language: {target}\n"
    for t in transcripts:
        req += f"Transcript ({t['label']}, detected language {t['language']}): {t['text'] or '(empty)'}\n"
    req += f"Speaker on screen: {look}\n"
    req += f"Organizers' notes about the event: {notes or '(none given)'}\n"
    import rules
    req += rules.for_prompt()
    client = anthropic.Anthropic()
    last = ""
    for _ in range(2):
        with client.beta.messages.stream(
            model=MODEL, max_tokens=16000, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            system=TRANSLATE_SYSTEM, output_config={"effort": "medium"},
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
        if out and isinstance(out.get("captions"), list):
            out["captions"] = [str(c).strip() for c in out["captions"] if str(c).strip()][:4]
            return out
        last = text[:200]
    raise RuntimeError(f"התרגום לא החזיר תשובה תקינה: {last}")


def retime(q: dict) -> None:
    """מחלק את זמן הדיבור בין הכתוביות לפי אורך הטקסט של כל אחת."""
    caps = [c for c in q["captions"] if c["text"].strip()]
    a, b = q["speech"]
    total_chars = sum(len(c["text"]) for c in caps) or 1
    t = a
    for c in caps:
        d = max(1.2, (b - a) * len(c["text"]) / total_chars)
        c["start"], c["end"] = round(t, 2), round(min(t + d, q["dur"] - 0.15), 2)
        t += d
    q["captions"] = caps


def _key(quotes: list[dict], lang: str) -> str:
    return json.dumps([lang] + [[q["clip"], q["start"], q["dur"]] for q in quotes])


def draft(event_dir: Path, job: Job, seq: list[dict], log=print) -> dict:
    """טיוטת כתוביות לכל הציטוטים. אם כבר יש טיוטה לאותם ציטוטים ושפה - מחזירה אותה (כולל תיקוני המשתמש)."""
    work = event_dir / "work"
    out_dir = work / "subtitles"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = work / "subtitles.json"
    segs = [(i, s) for i, s in enumerate(seq) if s["type"] == "quote"]
    key = _key([s for _, s in segs], job.subtitle_language)
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("key") == key:
            return old
    target = SUBTITLE_LANGUAGES[job.subtitle_language][0]
    quotes = []
    for k, (i, s) in enumerate(segs):
        log(f"  כתוביות: ציטוט {k + 1} מתוך {len(segs)} - תמלול ותרגום")
        src = event_dir / "raw" / s["clip"]
        wav = out_dir / f"quote_{k}.wav"
        if s.get("audio"):  # יש הקלטה נקייה מסונכרנת - התמלול מדויק יותר ממנה
            _cut_audio(event_dir / s["audio"]["file"], s["audio"]["start"], s["dur"], wav)
        else:
            _cut_audio(src, s["start"], s["dur"], wav)
        auto = _stt(wav)
        transcripts = [{"label": "automatic language detection", **auto}]
        if s.get("text"):
            transcripts.append({"label": "editor's reading of this quote, from a longer transcript", "language": "?",
                                "text": s["text"]})
        if auto["language"] not in ("yid", "yi"):
            try:
                transcripts.append({"label": "forced Yiddish", **_stt(wav, "yid")})
            except RuntimeError:
                pass
        tr = _translate(transcripts, target, job.event_notes, s.get("note", ""))
        words = auto["words"]
        speech = [max(0.2, words[0]["start"]), min(s["dur"] - 0.2, words[-1]["end"] + 0.3)] if words else [0.3, s["dur"] - 0.3]
        q = {"index": i, "clip": s["clip"], "start": s["start"], "dur": s["dur"], "speech": speech,
             "original": tr.get("original", auto["text"]), "transcript": auto["text"],
             "speaker_name": tr.get("speaker_name", ""), "speaker_title": tr.get("speaker_title", ""),
             "confidence": tr.get("confidence", "low"), "note_he": tr.get("note_he", ""),
             "captions": [{"text": c} for c in tr["captions"]], "preview": f"quote_{k}.mp4"}
        retime(q)
        _preview(src, s["start"], s["dur"], out_dir / q["preview"])
        quotes.append(q)
    data = {"key": key, "language": job.subtitle_language, "direction": job.text_direction,
            "approved": False, "quotes": quotes}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return data


def _preview(src: Path, start: float, dur: float, out: Path) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(src),
                    "-vf", "scale=960:-2,format=yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
                    "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(out)], check=True)


def apply_review(event_dir: Path, edits: list[dict]) -> dict:
    """שומר את תיקוני המשתמש: שם, תפקיד, וטקסט הכתוביות (שורה = כתובית)."""
    path = event_dir / "work" / "subtitles.json"
    data = apply_edits(json.loads(path.read_text(encoding="utf-8")), edits)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return data


def apply_edits(data: dict, edits: list[dict]) -> dict:
    for q, e in zip(data["quotes"], edits):
        q["speaker_name"] = e.get("speaker_name", "").strip()
        q["speaker_title"] = e.get("speaker_title", "").strip()
        lines = [l.strip() for l in e.get("captions", "").splitlines() if l.strip()]
        q["captions"] = [{"text": l} for l in lines]
        retime(q)
    data["approved"] = True
    return data


def load_approved(event_dir: Path, seq: list[dict], lang: str) -> dict | None:
    path = event_dir / "work" / "subtitles.json"
    if lang == "none" or not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    segs = [s for s in seq if s["type"] == "quote"]
    if not data.get("approved") or data.get("key") != _key(segs, lang):
        return None
    return data


# ---------- עיצוב וצריבה ----------

_HEBREW = re.compile(r"[\u0590-\u05FF]")


def _shape(text: str, direction: str = "ltr") -> str:
    """טקסט עם אותיות עבריות/יידיש מסודר לתצוגה מימין לשמאל (גם בתוך סרטון באנגלית)."""
    return get_display(text) if _HEBREW.search(text) else text


def _font(text: str, role: str, direction: str, size: int):
    """גופן שיש בו את האותיות של הטקסט: Georgia/Segoe לאנגלית, Arial לעברית ויידיש."""
    d = "rtl" if _HEBREW.search(text) else direction
    return ImageFont.truetype(FONTS[d][role], size)


def _wrap(draw, text: str, font, max_w: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = f"{cur} {w}".strip()
        if draw.textlength(t, font=font) <= max_w or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    return lines + ([cur] if cur else [])


def _shadowed(layer_text: Image.Image) -> Image.Image:
    alpha = layer_text.split()[3]
    shadow = Image.new("RGBA", layer_text.size, (0, 0, 0, 0))
    shadow.putalpha(alpha.filter(ImageFilter.GaussianBlur(6)).point(lambda v: int(v * 0.85)))
    out = Image.new("RGBA", layer_text.size, (0, 0, 0, 0))
    out.alpha_composite(shadow, (3, 4))
    out.alpha_composite(layer_text)
    return out


def caption_png(text: str, direction: str, out: Path) -> None:
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    font = _font(text, "cap", direction, 52)
    lines = _wrap(d, text, font, 1500)[:2]
    y = 1000 - 66 * len(lines)
    for line in lines:
        shown = _shape(line, direction)
        w = d.textlength(shown, font=font)
        d.text(((W - w) / 2, y), shown, font=font, fill=(255, 255, 255, 255),
               stroke_width=2, stroke_fill=(0, 0, 0, 200))
        y += 66
    _shadowed(img).save(out)


def lower_third_png(name: str, title: str, direction: str, colors: dict, out: Path) -> None:
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    f_name = _font(name, "name", direction, 50)
    f_title = _font(title or name, "title", direction, 34)
    name_s, title_s = _shape(name, direction), _shape(title, direction)
    w = max(d.textlength(name_s, font=f_name), d.textlength(title_s, font=f_title) if title else 0) + 70
    top, height = 690, 130 if title else 86
    rtl = direction == "rtl"
    x0 = W - 110 - w if rtl else 110
    # לוח כהה שקוף-למחצה, שמתפוגג לכיוון הסוף
    panel = Image.new("RGBA", (int(w), height), (0, 0, 0, 0))
    pd = ImageDraw.Draw(panel)
    for x in range(int(w)):
        k = x / w if not rtl else 1 - x / w
        pd.line([(x, 0), (x, height)], fill=(1, 30, 26, int(200 * (1 - 0.6 * k))))
    img.alpha_composite(panel, (int(x0), top))
    gold = tuple(int(colors["accent"][i:i + 2], 16) for i in (1, 3, 5)) + (255,)
    cream = tuple(int(colors["text"][i:i + 2], 16) for i in (1, 3, 5)) + (255,)
    bar_x = int(x0 + w - 8) if rtl else int(x0)
    d.rectangle([bar_x, top, bar_x + 7, top + height], fill=gold)
    tx = (x0 + w - 35 - d.textlength(name_s, font=f_name)) if rtl else x0 + 35
    d.text((tx, top + 14), name_s, font=f_name, fill=(255, 255, 255, 255))
    if title:
        tx = (x0 + w - 35 - d.textlength(title_s, font=f_title)) if rtl else x0 + 35
        d.text((tx, top + 78), title_s, font=f_title, fill=cream)
    img.save(out)


def burn(src: Path, q: dict, direction: str, colors: dict, out: Path) -> None:
    """צורב על קטע הציטוט את שם הדובר ואת הכתוביות, עם הופעה והיעלמות רכות."""
    tmp = out.parent / (out.stem + "_layers")
    tmp.mkdir(exist_ok=True)
    layers = []  # (png, start, end)
    if q.get("speaker_name"):
        p = tmp / "lower.png"
        lower_third_png(q["speaker_name"], q.get("speaker_title", ""), direction, colors, p)
        layers.append((p, 0.5, min(4.0, q["dur"] - 0.4)))
    for j, c in enumerate(q["captions"]):
        p = tmp / f"cap_{j}.png"
        caption_png(c["text"], direction, p)
        layers.append((p, c["start"], c["end"]))
    if not layers:
        out.write_bytes(src.read_bytes())
        return
    inputs, graph, prev = ["-i", str(src)], [], "[0:v]"
    for n, (p, a, b) in enumerate(layers, start=1):
        inputs += ["-loop", "1", "-t", f"{q['dur'] + 0.5:.2f}", "-i", str(p)]
        f = 0.25 if n == 1 and q.get("speaker_name") else 0.12
        graph.append(f"[{n}:v]format=rgba,fade=t=in:st={a:.2f}:d={f}:alpha=1,"
                     f"fade=t=out:st={max(a, b - f):.2f}:d={f}:alpha=1[l{n}]")
        graph.append(f"{prev}[l{n}]overlay=0:0:shortest=1[v{n}]")
        prev = f"[v{n}]"
    subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", ";".join(graph),
                    "-map", prev, "-map", "0:a", "-c:v", "libx264", "-preset", "medium", "-crf", "17",
                    "-pix_fmt", "yuv420p", "-c:a", "copy", str(out)], check=True)
