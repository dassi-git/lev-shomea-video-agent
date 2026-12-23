"""ניתוח ויזואלי עם Claude: הסוכן "צופה" בחומר ומדרג כל רגע.

כדי לחסוך בעלות, 9 פריימים מקובצים לגיליון אחד (3x3) עם מספר על כל פריים,
ו-Claude מחזיר דירוג מובנה (JSON) לכל פריים. התוצאות נשמרות במטמון.
"""
from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path

import truststore

truststore.inject_into_ssl()  # נדרש מאחורי NetFree

import anthropic

import usage
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont

from media import Clip, frame_at

load_dotenv(Path(__file__).resolve().parent / ".env")

MODEL = "claude-opus-5-5"
# מצב ניתוח (נקבע בטופס): True = באץ' בחצי מחיר עם המתנה בתור; False = קריאות רגילות מיד, כמה במקביל.
# אותו מודל, אותן בקשות, אותה איכות - רק מחיר וזמן המתנה שונים.
USE_BATCH = True
PARALLEL = 6  # כמה קריאות רגילות במקביל לכל קליפ


def _pmap(fn, items):
    """הרצה במקביל, תוצאות בסדר המקורי."""
    from concurrent.futures import ThreadPoolExecutor
    items = list(items)
    if len(items) <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=min(PARALLEL, len(items))) as pool:
        return list(pool.map(fn, items))
TILE_W, TILE_H, COLS, ROWS = 480, 270, 3, 3
PER_SHEET = COLS * ROWS
MAX_FRAMES_PER_CLIP = 126  # 14 גיליונות לכל היותר לקליפ

SHOT_TYPES = ["speaker_closeup", "speaker_wide", "crowd_wide", "crowd_close", "venue_detail", "transition_or_blurry", "other"]

SCHEMA = {
    "type": "object",
    "properties": {
        "frames": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "shot": {"type": "string", "enum": SHOT_TYPES},
                    "quality": {"type": "integer", "description": "1-10: focus, exposure, framing, stability"},
                    "expressiveness": {"type": "integer", "description": "1-10: emotion, gesture, energy, how engaging the moment looks"},
                    "usable": {"type": "boolean"},
                    "note": {"type": "string", "description": "few words, English"},
                },
                "required": ["id", "shot", "quality", "expressiveness", "usable", "note"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["frames"],
    "additionalProperties": False,
}

SYSTEM = (
    "You are a senior video editor reviewing raw footage of a community event, to cut a short, "
    "dignified, professional highlight video. You receive contact sheets of numbered frames. "
    "Rate every numbered frame honestly; most frames of a long talk look similar, so use the full "
    "1-10 range to separate the strongest moments (clear face, eyes open, expressive gesture, "
    "good composition) from ordinary or flawed ones (eyes closed, mid-blink, looking down at notes, "
    "motion blur, people blocking the view). Return one entry per numbered frame."
)


def sample_times(clip: Clip) -> list[float]:
    n = int(min(MAX_FRAMES_PER_CLIP, max(PER_SHEET, clip.duration)))  # קליפ קצר: פריים בשנייה
    n = max(1, min(n, int(clip.duration * 2)))
    step = clip.duration / n
    return [round(step * (i + 0.5), 2) for i in range(n)]


def _font(size: int):
    try:
        return ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", size)
    except OSError:
        return ImageFont.load_default()


def build_sheet(clip: Clip, times: list[float], first_id: int) -> bytes:
    sheet = Image.new("RGB", (TILE_W * COLS, TILE_H * ROWS), (0, 0, 0))
    draw = ImageDraw.Draw(sheet)
    font = _font(34)
    for i, t in enumerate(times):
        tile = Image.open(io.BytesIO(frame_at(clip.path, t, TILE_W))).convert("RGB")
        tile = tile.resize((TILE_W, TILE_H))
        x, y = (i % COLS) * TILE_W, (i // COLS) * TILE_H
        sheet.paste(tile, (x, y))
        label = str(first_id + i)
        draw.rectangle([x, y, x + 20 + 22 * len(label), y + 44], fill=(255, 220, 0))
        draw.text((x + 8, y + 3), label, fill=(0, 0, 0), font=font)
    buf = io.BytesIO()
    sheet.save(buf, "JPEG", quality=85)
    return buf.getvalue()


FORMAT_HELP = (
    'Reply with only a JSON object: {"frames":[{"id":int,"shot":one of '
    + json.dumps(SHOT_TYPES)
    + ',"quality":1-10,"expressiveness":1-10,"usable":bool,"note":"few words"}]} '
    "with exactly one entry per numbered frame."
)


def _valid(frames: list, ids: range) -> bool:
    keys = {"id", "shot", "quality", "expressiveness", "usable", "note"}
    return (
        isinstance(frames, list)
        and {f.get("id") for f in frames if isinstance(f, dict)} >= set(ids)
        and all(keys <= f.keys() and f["shot"] in SHOT_TYPES for f in frames)
    )


def _ask(client: anthropic.Anthropic, sheet: bytes, ids: range, context: str) -> list[dict]:
    # הערה: output_config.format החזיר תשובות ריקות עם תמונות, לכן JSON לפי הוראה + אימות שלנו
    content = [
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                     "data": base64.standard_b64encode(sheet).decode()}},
        {"type": "text", "text": f"{context}\nRate frames {ids.start}-{ids.stop - 1}. {FORMAT_HELP}"},
    ]
    for attempt in range(2):
        # סטרימינג עם תקרה גבוהה: החשיבה של המודל נספרת בתוך max_tokens
        with client.beta.messages.stream(
            model=MODEL,
            max_tokens=32000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            system=SYSTEM,
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": content}],
        ) as stream:
            resp = stream.get_final_message()
            usage.add(resp.usage)
        if resp.stop_reason == "refusal":
            raise RuntimeError(f"Claude declined: {resp.stop_details}")
        text = "".join(b.text for b in resp.content if b.type == "text")
        try:
            frames = json.loads(text[text.index("{"): text.rindex("}") + 1])["frames"]
            if _valid(frames, ids):
                return frames
        except (ValueError, KeyError):
            pass
        print(f"    תשובה לא תקינה (ניסיון {attempt + 1}), מנסה שוב", flush=True)
    raise RuntimeError(f"לא התקבל דירוג תקין לפריימים {ids.start}-{ids.stop - 1}")


FACE_CHECK = (
    "For each numbered frame, decide if the speaker's face is clearly presentable in a highlight video: "
    "face visible and not hidden by the hat brim or a hand, head not bowed toward notes, eyes not closed. "
    'Reply with only a JSON object: {"frames":[{"id":int,"ok":bool,"why":"few words"}]} with one entry per frame.'
)


def check_faces(client: anthropic.Anthropic, frames: list[bytes], batch: bool = False) -> list[bool]:
    """בדיקה ממוקדת לרגעי דובר שנבחרו: האם הפנים גלויות ומכובדות.

    batch=True: כל הגיליונות נשלחים יחד בחצי מחיר (לשלב הניתוח, שאינו דחוף).
    """
    sheets = {}
    for start in range(0, len(frames), PER_SHEET):
        chunk = frames[start:start + PER_SHEET]
        sheet = Image.new("RGB", (TILE_W * COLS, TILE_H * ROWS), (0, 0, 0))
        draw = ImageDraw.Draw(sheet)
        for i, jpg in enumerate(chunk):
            x, y = (i % COLS) * TILE_W, (i // COLS) * TILE_H
            sheet.paste(Image.open(io.BytesIO(jpg)).convert("RGB").resize((TILE_W, TILE_H)), (x, y))
            draw.rectangle([x, y, x + 64, y + 44], fill=(255, 220, 0))
            draw.text((x + 8, y + 3), str(start + i), fill=(0, 0, 0), font=_font(34))
        buf = io.BytesIO()
        sheet.save(buf, "JPEG", quality=85)
        sheets[f"f{start}"] = (range(start, start + len(chunk)), buf.getvalue())

    def params(ids, jpg):
        return {"model": MODEL, "max_tokens": 32000, "system": SYSTEM, "output_config": {"effort": "low"},
                "messages": [{"role": "user", "content": [
                    _image(jpg), {"type": "text", "text": f"Frames {ids.start}-{ids.stop - 1}. {FACE_CHECK}"}]}]}

    use_batch = batch and USE_BATCH and len(sheets) > 1
    got = run_batch(client, {k: params(*v) for k, v in sheets.items()}, "בדיקת פנים") if use_batch else {}

    def one(item):
        k, (ids, jpg) = item
        if k in got:
            text = _text(got[k])
        else:
            with client.beta.messages.stream(betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                                             **params(ids, jpg)) as stream:
                resp = stream.get_final_message()
            usage.add(resp.usage)
            text = _text(resp)
        try:
            ok = {f["id"]: bool(f["ok"]) for f in json.loads(text[text.index("{"): text.rindex("}") + 1])["frames"]}
        except (ValueError, KeyError, TypeError):
            ok = {}
        return [ok.get(i, False) for i in ids]  # בספק - לא מאשרים

    results: list[bool] = []
    for r in _pmap(one, sheets.items()):
        results += r
    return results


def run_batch(client: anthropic.Anthropic, requests: dict[str, dict], label: str = "",
              timeout_min: int = 45) -> dict:
    """שולח בקשות כבאץ' (חצי מחיר, אותו מודל ואותה איכות) ומחזיר {id: message}.

    בקשה שנכשלה / לא חזרה בזמן - פשוט לא תופיע בתוצאה, והקורא ישלים אותה בקריאה רגילה.
    """
    if not requests:
        return {}
    try:
        b = client.messages.batches.create(requests=[{"custom_id": k, "params": p} for k, p in requests.items()])
    except Exception as e:
        print(f"    באץ' לא זמין ({e}); ממשיכים בקריאות רגילות", flush=True)
        return {}
    print(f"  {label}: {len(requests)} בקשות נשלחו בחצי מחיר, ממתינים לתוצאות...", flush=True)
    start = time.time()
    while True:
        b = client.messages.batches.retrieve(b.id)
        if b.processing_status == "ended":
            break
        if time.time() - start > timeout_min * 60:
            client.messages.batches.cancel(b.id)
            print("    הבאץ' לוקח יותר מדי זמן - משלימים בקריאות רגילות", flush=True)
            break
        time.sleep(15)
    out = {}
    for r in client.messages.batches.results(b.id):
        if r.result.type == "succeeded":
            out[r.custom_id] = r.result.message
            usage.add(r.result.message.usage, batch=True)
    return out


def _text(msg) -> str:
    return "".join(blk.text for blk in msg.content if blk.type == "text")


def _parse_rating(text: str, ids: range) -> list | None:
    try:
        frames = json.loads(text[text.index("{"): text.rindex("}") + 1])["frames"]
        return frames if _valid(frames, ids) else None
    except (ValueError, KeyError, TypeError):
        return None


def _image(jpg: bytes) -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.standard_b64encode(jpg).decode()}}


def analyze_clip(clip: Clip, cache_dir: Path, event_notes: str = "") -> list[dict]:
    cache = cache_dir / f"{clip.path.stem}.vision.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    client = anthropic.Anthropic()
    times = sample_times(clip)
    context = f"Clip: {clip.name}, {clip.duration:.0f}s long."
    if event_notes:
        context += f"\nAbout the event (from the organizers): {event_notes}"

    chunks = [(range(s, s + len(times[s:s + PER_SHEET])), times[s:s + PER_SHEET])
              for s in range(0, len(times), PER_SHEET)]
    sheets = {f"s{ids.start}": build_sheet(clip, chunk, ids.start) for ids, chunk in chunks}
    reqs = {k: {"model": MODEL, "max_tokens": 32000, "system": SYSTEM, "output_config": {"effort": "low"},
                "messages": [{"role": "user", "content": [
                    _image(sheets[k]),
                    {"type": "text", "text": f"{context}\nRate frames {ids.start}-{ids.stop - 1}. {FORMAT_HELP}"}]}]}
            for k, (ids, _) in zip(sheets, chunks)}
    got = run_batch(client, reqs, clip.name) if USE_BATCH else {}

    def rate(item):
        ids, _ = item
        k = f"s{ids.start}"
        frames = _parse_rating(_text(got[k]), ids) if k in got else None
        if frames is None:  # מצב מהיר / לא חזר מהבאץ' / לא תקין - קריאה רגילה
            frames = _ask(client, sheets[k], ids, context)
        return frames

    results: list[dict] = []
    for (ids, chunk), frames in zip(chunks, _pmap(rate, chunks)):
        rated = {f["id"]: f for f in frames}
        for i, t in zip(ids, chunk):
            f = rated.get(i, {"shot": "other", "quality": 0, "expressiveness": 0, "usable": False, "note": "missing"})
            results.append({"t": t, **{k2: f[k2] for k2 in ("shot", "quality", "expressiveness", "usable", "note")}})
    print(f"  {clip.name}: {len(times)} פריימים נותחו", flush=True)

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    return results
