"""תמונות סטילס מהאירוע (תיקיית photos): עוד זוויות של הקהל והדוברים, משולבות בעריכה עם תנועת מצלמה.

כל תמונה מדורגת פעם אחת (גיליון של 9 תמונות ממוספרות -> Claude, כמו בניתוח הסרטונים), והדירוג נשמר.
תמונות טובות נכנסות לניתוח כ"צילומי קהל" (kind=crowd, src=photos) - ומשם לעריכה כמו כל צילום אחר.
"""
from __future__ import annotations

import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

import vision

PHOTO_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
SHOTS = ["crowd_faces", "crowd_backs", "single_person", "speaker", "venue_detail", "blurry_or_bad", "other"]
CROWD_SHOTS = {"crowd_faces", "crowd_backs"}  # מותר להראות בזמן שדובר מדבר (אין בהם דובר אחר)
PHOTO_S = 3.0  # "אורך" סמלי לרגע של תמונה (העריכה קובעת כמה זמן היא מוצגת)

RATE_SYSTEM = (
    "You review still photos from a community event (a Torah lecture to a large audience) for a highlight video. "
    "The organizers want viewers to SEE THE AUDIENCE'S FACES - many faces at once, attentive and engaged - "
    "not one single person and not rows of backs of heads. Rate every numbered photo honestly.\n"
    "shot: crowd_faces = many audience faces clearly visible from the front or side; crowd_backs = audience "
    "mostly seen from behind; single_person = one or two people fill the frame; speaker = a speaker at the "
    "podium or dais is the subject; venue_detail; blurry_or_bad; other.\n"
    "faces: 0-10, how many audience faces are clearly visible (0 none, 5 about a dozen, 10 dozens or more).\n"
    "quality: 1-10 focus, exposure, composition. usable: false if blurry, badly exposed, awkward or unflattering "
    "(eyes closed, mouth full, someone yawning or on a phone in the foreground).\n"
    'Reply with only JSON: {"photos":[{"id":int,"shot":"...","faces":0-10,"quality":1-10,"usable":bool,'
    '"note":"few words"}]} with exactly one entry per numbered photo.'
)


def load(path: Path) -> Image.Image:
    """תמונה בכיוון הנכון (לפי נתוני המצלמה), ב-RGB."""
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def _sheet(files: list[Path], first_id: int) -> bytes:
    tw, th = vision.TILE_W, vision.TILE_H
    sheet = Image.new("RGB", (tw * vision.COLS, th * vision.ROWS), (0, 0, 0))
    draw = ImageDraw.Draw(sheet)
    font = vision._font(34)
    for i, f in enumerate(files):
        tile = ImageOps.fit(load(f), (tw, th))
        x, y = (i % vision.COLS) * tw, (i // vision.COLS) * th
        sheet.paste(tile, (x, y))
        label = str(first_id + i)
        draw.rectangle([x, y, x + 20 + 22 * len(label), y + 44], fill=(255, 220, 0))
        draw.text((x + 8, y + 3), label, fill=(0, 0, 0), font=font)
    buf = io.BytesIO()
    sheet.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def moments(event_dir: Path, notes: str = "", log=print) -> list[dict]:
    folder = event_dir / "photos"
    if not folder.is_dir():
        return []
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in PHOTO_EXT)
    skipped = sorted(p.name for p in folder.iterdir() if p.is_file() and p.suffix.lower() not in PHOTO_EXT)
    if skipped:
        log(f"  תמונות שלא נתמכות (צריך JPG או PNG): {', '.join(skipped[:5])}")
    if not files:
        return []
    cache_path = event_dir / "work" / "photos.json"
    cache_path.parent.mkdir(exist_ok=True)
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    sig = {f.name: f"{f.stat().st_size}-{int(f.stat().st_mtime)}" for f in files}
    todo = [f for f in files if cache.get(f.name, {}).get("sig") != sig[f.name] or "faces" not in cache[f.name]]
    if todo:
        log(f"  ניתוח תמונות: {len(todo)} תמונות חדשות")
        client = vision.anthropic.Anthropic()
        context = "These are still photos from the event (not video frames)."
        if notes:
            context += f" About the event: {notes[:1500]}"
        per = vision.PER_SHEET
        groups = [todo[k:k + per] for k in range(0, len(todo), per)]
        done = [0]

        def rate(group):
            ids = range(1, len(group) + 1)
            try:
                rated = {r["id"]: r for r in _rate(client, _sheet(group, 1), ids, context)}
            except Exception as e:  # קבוצה בעייתית לא עוצרת את הסרטון
                log(f"  ניתוח קבוצת תמונות נכשל ({e}) - הן לא ישולבו הפעם")
                return
            for i, f in zip(ids, group):
                r = rated.get(i, {})
                cache[f.name] = {"sig": sig[f.name], "taken": _taken(f), **{x: r.get(x) for x in
                                                                             ("shot", "faces", "quality", "usable", "note")}}
            done[0] += len(group)
            if done[0] < len(todo):
                log(f"  ניתוח תמונות: {done[0]} מתוך {len(todo)}")

        # כמה גיליונות במקביל: אותן בקשות בדיוק, רק בלי לחכות לכל אחת בתורה
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(rate, groups))
        cache_path.parent.mkdir(exist_ok=True)
        cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")

    # רק תמונות של קהל: תמונה של רב לא תופיע בזמן שרב אחר מדבר, ותמונה של אדם בודד לא מתאימה לבקשה
    cand = [f for f in files if (r := cache.get(f.name)) and r.get("usable") and r.get("shot") in CROWD_SHOTS]
    # מדדים טכניים על התמונה המלאה (הדירוג של Claude נעשה על תמונה קטנה ולא רואה פוקוס):
    # חדות בגודל מסך מלא, וטביעת אצבע חזותית לזיהוי תמונות כמעט זהות
    need = [f for f in cand if "sharp" not in cache[f.name]]
    if need:
        with ThreadPoolExecutor(max_workers=6) as pool:
            for f, (sharp, h) in zip(need, pool.map(_measure, need)):
                cache[f.name].update(sharp=sharp, hash=h)
        cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    sharps = sorted(cache[f.name]["sharp"] for f in cand) or [0]
    out = []
    for f in cand:
        r = cache[f.name]
        faces, quality = r.get("faces") or 0, r.get("quality") or 0
        sharp10 = 10 * sum(s <= r["sharp"] for s in sharps) / len(sharps)  # דירוג חדות יחסי, 0-10
        score = round(0.45 * faces + 0.25 * quality + 0.3 * sharp10, 2)
        out.append({"clip": f.name, "src": "photos", "start": 0.0, "end": PHOTO_S, "kind": "crowd",
                    "score": score, "faces": faces, "note": f"photo: {r.get('note', '')}", "shot": r.get("shot"),
                    "taken": r.get("taken") or 0, "_hash": r["hash"], "_sharp10": sharp10})
    # תמונות דומות (אותו רצף צילום, או אותה זווית על אותם אנשים) - נשארת רק הטובה ביותר
    best = []
    for m in sorted(out, key=lambda m: -m["score"]):
        if any(abs(m["taken"] - b["taken"]) <= 6 or _similar(m["_hash"], b["_hash"]) for b in best):
            continue
        best.append(m)
    # בדיקה קפדנית אחרונה של המועמדות המובילות, בגודל גדול: האם התמונה תיראה מקצועית ליד הווידאו
    best = [m for m in best if m["_sharp10"] >= 3]  # מטושטשות במיוחד - לא מגיעות לבדיקה
    # בודקים בסבבים, מהטובות למטה, עד שיש מספיק תמונות שעברו (או שנגמרו המועמדות)
    for k in range(0, min(len(best), REVIEW_MAX), REVIEW_TOP):
        if sum(_ok(cache[m["clip"]]) for m in best[:k]) >= WANT_PHOTOS:
            break
        _pro_review(event_dir, best[k:k + REVIEW_TOP], cache, cache_path, log)
    final = [m for m in best if _ok(cache[m["clip"]])]
    for m in final:
        m.pop("_hash", None), m.pop("_sharp10", None)
    log(f"  תמונות קהל שישולבו בעריכה: {len(final)} (מתוך {len(files)}; נבחרו החדות והמקצועיות, בלי כפילויות)")
    return sorted(final, key=lambda m: m["taken"])


REVIEW_TOP = 16   # כמה תמונות נבדקות בכל סבב של הבדיקה הקפדנית
WANT_PHOTOS = 8   # כמה תמונות טובות מספיקות (סרטון משתמש בכ-4-8)
REVIEW_MAX = 64   # לא בודקים יותר מזה (עלות)

PRO_SYSTEM = (
    "You are the senior editor of a professional highlight video of a Torah lecture. Each numbered photo would be "
    "shown full screen for about 2 seconds, between sharp 4K video shots, while the speaker keeps talking. "
    "Keep a photo ONLY if it looks professional and clearly shows many audience faces: faces sharp and in focus, "
    "natural color and exposure, eye-level or gentle angle, a clean frame. Reject it if: any audience faces are soft "
    "or blurry, there is visible equipment (tripods, cables, camera bags, light stands, microphone stands), the floor "
    "or empty benches take a large part of the frame, someone close to the lens blocks the view or has his back to "
    "the camera, the angle is awkward (steeply from above, tilted), harsh flash or strong noise, or anything "
    "unflattering. Be strict - when in doubt, reject.\n"
    'Reply with only JSON: {"photos":[{"id":int,"keep":bool,"why":"few words"}]} with one entry per photo.'
)


def _measure(f: Path) -> tuple[float, str]:
    """חדות (שונות של לפלסיאן בגודל מסך מלא) וטביעת אצבע חזותית (dHash 16x16)."""
    import numpy as np
    im = Image.open(f)
    im.draft("L", (2000, 2000))  # פענוח מהיר של JPEG גדול בגודל מוקטן
    im = ImageOps.exif_transpose(im).convert("L")
    w = 1920
    g = np.asarray(im.resize((w, max(1, int(im.height * w / im.width))), Image.BILINEAR), dtype=np.float32)
    h, ww = g.shape
    c = g[h // 6: h * 5 // 6, ww // 8: ww * 7 // 8]  # המרכז, שם הפנים
    lap = c[1:-1, 1:-1] * -4 + c[:-2, 1:-1] + c[2:, 1:-1] + c[1:-1, :-2] + c[1:-1, 2:]
    small = np.asarray(im.resize((17, 16), Image.BILINEAR), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return float(lap.var()), "".join("1" if b else "0" for b in bits)


def _similar(h1: str, h2: str) -> bool:
    """אותה תמונה בערך (אותה זווית ואותם אנשים), גם אם צולמה דקה אחרי."""
    # מתוך 256 ביטים. נמדד באירוע אמיתי: שתי תמונות כמעט זהות (19 שניות הפרש) = 67; זוגות רגילים 109 ומעלה
    return sum(a != b for a, b in zip(h1, h2)) <= 80


def _ok(r: dict) -> bool:
    """עברה את הבדיקה הקפדנית - לפי הכללים הקבועים הנוכחיים של הארגון."""
    import rules
    return r.get("pro") is True and r.get("pro_rules", "") == rules.key()


def _pro_review(event_dir: Path, cands: list[dict], cache: dict, cache_path: Path, log=print) -> None:
    import rules
    rk = rules.key()
    # תמונה נבדקת שוב אם הכללים הקבועים של הארגון השתנו מאז שנבדקה
    todo = [m for m in cands if "pro" not in cache[m["clip"]] or cache[m["clip"]].get("pro_rules", "") != rk]
    if not todo:
        return
    system = PRO_SYSTEM + rules.for_prompt()
    import base64
    import re
    import usage
    log(f"  בדיקה קפדנית של {len(todo)} התמונות המובילות (חדות, ציוד בפריים, זווית)")
    client = vision.anthropic.Anthropic()
    groups = [todo[k:k + 4] for k in range(0, len(todo), 4)]

    def one(group):
        sheet = Image.new("RGB", (1920, 1080), (0, 0, 0))
        draw = ImageDraw.Draw(sheet)
        for i, m in enumerate(group):  # 2x2, כל תמונה 960x540 - מספיק כדי לראות פוקוס וציוד
            x, y = (i % 2) * 960, (i // 2) * 540
            sheet.paste(ImageOps.fit(load(event_dir / "photos" / m["clip"]), (960, 540)), (x, y))
            draw.rectangle([x, y, x + 46, y + 44], fill=(255, 220, 0))
            draw.text((x + 12, y + 3), str(i + 1), fill=(0, 0, 0), font=vision._font(34))
        buf = io.BytesIO()
        sheet.save(buf, "JPEG", quality=90)
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                "data": base64.standard_b64encode(buf.getvalue()).decode()}},
                   {"type": "text", "text": f"Photos 1-{len(group)}."}]
        for _ in range(2):
            with client.beta.messages.stream(
                model=vision.MODEL, max_tokens=16000, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                system=system, output_config={"effort": "medium"},
                messages=[{"role": "user", "content": content}],
            ) as s:
                resp = s.get_final_message()
            usage.add(resp.usage)
            text = "".join(b.text for b in resp.content if b.type == "text")
            mm = re.search(r"\{.*\}", text, re.S)
            try:
                res = {p["id"]: p for p in json.loads(mm.group(0))["photos"]}
                if set(res) >= set(range(1, len(group) + 1)):
                    for i, m in enumerate(group, start=1):
                        cache[m["clip"]]["pro"] = bool(res[i].get("keep"))
                        cache[m["clip"]]["pro_why"] = str(res[i].get("why", ""))
                        cache[m["clip"]]["pro_rules"] = rk
                    return
            except (AttributeError, json.JSONDecodeError, KeyError, TypeError):
                pass
        # בלי תשובה תקינה - לא מסתכנים בתמונה שלא נבדקה

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(one, groups))
    finally:
        cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")


def _taken(f: Path) -> float:
    """זמן הצילום מנתוני המצלמה (EXIF); אם אין - זמן הקובץ."""
    from datetime import datetime
    try:
        exif = Image.open(f).getexif()
        raw = exif.get_ifd(0x8769).get(36867) or exif.get(306)
        if raw:
            return datetime.strptime(str(raw).strip(), "%Y:%m:%d %H:%M:%S").timestamp()
    except Exception:
        pass
    return f.stat().st_mtime


def _rate(client, sheet: bytes, ids: range, context: str) -> list[dict]:
    import base64
    import re
    import usage
    content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                            "data": base64.standard_b64encode(sheet).decode()}},
               {"type": "text", "text": f"{context}\nRate photos {ids.start}-{ids.stop - 1}."}]
    for _ in range(2):
        with client.beta.messages.stream(
            model=vision.MODEL, max_tokens=16000, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            system=RATE_SYSTEM, output_config={"effort": "low"},
            messages=[{"role": "user", "content": content}],
        ) as s:
            resp = s.get_final_message()
        usage.add(resp.usage)
        text = "".join(b.text for b in resp.content if b.type == "text")
        m = re.search(r"\{.*\}", text, re.S)
        try:
            photos = json.loads(m.group(0))["photos"]
            if {p.get("id") for p in photos} >= set(ids):
                return photos
        except (AttributeError, json.JSONDecodeError, KeyError, TypeError):
            pass
    raise RuntimeError("לא התקבל דירוג תקין לתמונות")
