"""פתיח וסגיר מונפשים, מצוירים פריים-פריים (בלי תוכנת עריכה).

הפתיח: רקע בצבע הארגון, הלוגו נכנס בעדינות, קו זהב נפתח, והכותרת והתאריך מופיעים.
הסגיר: הלוגואים זה לצד זה ונמוגים לשחור.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1920, 1080
FPS_NUM, FPS_DEN = 24000, 1001
FPS = FPS_NUM / FPS_DEN


def _hex(c: str) -> tuple[int, int, int]:
    return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))


def _ease(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3  # האטה עדינה בסוף התנועה


def _phase(t: float, start: float, length: float) -> float:
    return _ease((t - start) / length)


def background(center: str, edge: str) -> Image.Image:
    """רקע רדיאלי: בהיר במרכז, כהה בשוליים."""
    y, x = np.mgrid[0:H, 0:W]
    d = np.sqrt(((x - W / 2) / (W * 0.62)) ** 2 + ((y - H * 0.42) / (H * 0.75)) ** 2).clip(0, 1)[..., None]
    img = np.array(_hex(center)) * (1 - d) + np.array(_hex(edge)) * d
    return Image.fromarray(img.astype(np.uint8), "RGB")


def _font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(f"C:/Windows/Fonts/{name}", size)


def _paste_scaled(frame: Image.Image, logo: Image.Image, cx: int, cy: int, height: int, alpha: float,
                  glow: tuple | None = None) -> None:
    if alpha <= 0:
        return
    # לוגו רחב (למשל לוגו עם כיתוב לרוחב) מוקטן כך שייכנס כולו למסך, עם שוליים
    max_w = 1250
    if logo.width * height / logo.height > max_w:
        height = max(2, int(height * max_w / (logo.width * height / logo.height)))
    w = int(logo.width * height / logo.height)
    im = logo.resize((w, height), Image.LANCZOS)
    x, y = cx - w // 2, cy - height // 2
    if glow:  # הילה + צל רכים מאחורי הלוגו, כדי שיבלוט גם על רקע בצבע דומה
        pad = 60
        mask = Image.new("L", (w + 2 * pad, height + 2 * pad))
        mask.paste(im.getchannel("A"), (pad, pad))
        soft = mask.filter(ImageFilter.GaussianBlur(22))
        shadow = Image.new("RGBA", mask.size, (0, 0, 0, 0))
        shadow.putalpha(soft.point(lambda a: int(a * 0.55 * alpha)))
        frame.paste(shadow, (x - pad + 6, y - pad + 14), shadow)
        halo = Image.new("RGBA", mask.size, (*glow, 0))
        halo.putalpha(soft.point(lambda a: int(min(255, a * 1.4) * 0.35 * alpha)))
        frame.paste(halo, (x - pad, y - pad), halo)
    if alpha < 1:
        im.putalpha(im.getchannel("A").point(lambda a: int(a * alpha)))
    frame.paste(im, (x, y), im)


def _text(frame: Image.Image, text: str, font, cy: int, color: tuple, alpha: float, spacing: int = 0) -> None:
    if alpha <= 0 or not text:
        return
    layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    w = d.textlength(text, font=font) + spacing * (len(text) - 1)
    x = (W - w) / 2
    for ch in text:  # ריווח אותיות ידני - נותן מראה של כותרת מקצועית
        d.text((x, cy), ch, font=font, fill=(*color, int(255 * alpha)), anchor="lm")
        x += d.textlength(ch, font=font) + spacing
    frame.paste(layer, (0, 0), layer)


def _encode(frames, out: Path, seconds: float) -> None:
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", f"{FPS_NUM}/{FPS_DEN}", "-i", "-",
        "-f", "lavfi", "-t", f"{seconds}", "-i", "anullsrc=r=48000:cl=stereo",
        "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", str(out),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"קידוד נכשל: {out.name}")


def lockup(parts: list, colors: dict, top: list | None = None) -> Image.Image:
    """כמה פריטים זה לצד זה לפתיחה (לוגו / טקסט), עם קו זהב דק ביניהם. parts: מימין לשמאל.
    top: פריטים בשורה נפרדת מעל, במרכז (למשל לוגו ארוך מעל שני פריטים)."""
    from subtitles import _shape
    cream, gold = _hex(colors["text"]), _hex(colors["accent"])
    if top:
        up = lockup(top, colors)
        if up.height < 300:  # לוגו ארוך לבד בשורה - קצת יותר גדול, שלא ייראה קטן מעל השורה
            up = up.resize((int(up.width * 1.3), int(up.height * 1.3)), Image.LANCZOS)
        rows = [r for r in (up, lockup(parts, colors) if parts else None) if r is not None]
        gap = 70
        out = Image.new("RGBA", (max(r.width for r in rows), sum(r.height for r in rows) + gap * (len(rows) - 1)),
                        (0, 0, 0, 0))
        y = 0
        for r in rows:
            out.alpha_composite(r, ((out.width - r.width) // 2, y))
            y += r.height + gap
        return out
    imgs = []
    for p in parts:
        if isinstance(p, str):
            heb = bool(re.search(r"[\u0590-\u05FF]", p))
            font = _font("arialbd.ttf" if heb else "georgiab.ttf", 150)
            s = _shape(p) if heb else p
            box = ImageDraw.Draw(Image.new("RGBA", (1, 1))).textbbox((0, 0), s, font=font)
            im = Image.new("RGBA", (box[2] - box[0] + 40, box[3] - box[1] + 40), (0, 0, 0, 0))
            ImageDraw.Draw(im).text((20 - box[0], 20 - box[1]), s, font=font, fill=(*cream, 255))
            imgs.append(im)
        else:
            h = 360 if p.width < p.height * 1.6 else 170  # לוגו עגול גבוה יותר מלוגו רחב, שייראו מאוזנים
            imgs.append(p.resize((int(p.width * h / p.height), h), Image.LANCZOS))
    imgs = imgs[::-1]  # התמונה נבנית משמאל לימין
    gap, line_h = 80, 260
    height = max([line_h] + [i.height for i in imgs])
    width = sum(i.width for i in imgs) + (2 * gap + 4) * (len(imgs) - 1)
    out = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(out)
    x = 0
    for k, im in enumerate(imgs):
        out.alpha_composite(im, (x, (height - im.height) // 2))
        x += im.width
        if k < len(imgs) - 1:
            d.rectangle([x + gap, (height - line_h) // 2, x + gap + 3, (height + line_h) // 2], fill=(*gold, 255))
            x += 2 * gap + 4
    return out


def intro(out: Path, logo: Image.Image, title: str, subtitle: str | list[str], colors: dict, seconds: float = 6.0,
          logo_h: int = 480) -> None:
    """subtitle: שורת התאריך, או כמה שורות (למשל תאריך לועזי ומתחתיו תאריך עברי)."""
    from subtitles import _shape
    bg = background(colors["bg_center"], colors["bg_edge"])
    gold, cream = _hex(colors["accent"]), _hex(colors["text"])
    face, spacing = "georgiab.ttf", 6
    if re.search(r"[\u0590-\u05FF]", title):  # עברית/יידיש: גופן עברי וכיוון נכון, בלי ריווח אותיות
        title, face, spacing = _shape(title), "arialbd.ttf", 0
    else:
        title = title.upper()
    title_font = _font(face, 64)
    size = 64  # כותרת ארוכה מוקטנת כדי שתיכנס ברוחב המסך
    while size > 36 and ImageDraw.Draw(bg).textlength(title, font=title_font) + spacing * len(title) > 1600:
        size -= 2
        title_font = _font(face, size)
    subs = []  # (טקסט, גופן, ריווח) לכל שורה - שורה בעברית בגופן עברי ובכיוון הנכון
    for s in ([subtitle] if isinstance(subtitle, str) else subtitle):
        if re.search(r"[\u0590-\u05FF]", s):
            subs.append((_shape(s), _font("arial.ttf", 42), 0))
        else:
            subs.append((s, _font("georgia.ttf", 40), 3))

    def frames():
        for i in range(int(seconds * FPS)):
            t = i / FPS
            f = bg.copy()
            grow = _phase(t, 0.1, 1.0)
            _paste_scaled(f, logo, W // 2, 400, int(logo_h * (0.9 + 0.1 * grow)), grow, glow=gold)
            line = _phase(t, 0.7, 0.7)
            if line > 0:
                half = int(320 * line)
                ImageDraw.Draw(f).rectangle([W // 2 - half, 712, W // 2 + half, 714], fill=gold)
            _text(f, title, title_font, 785, cream, _phase(t, 1.0, 0.7), spacing=spacing)
            for k, (s, fnt, sp) in enumerate(subs):
                _text(f, s, fnt, 860 + 58 * k, gold, _phase(t, 1.4 + 0.25 * k, 0.7), spacing=sp)
            fade_out = 1 - _phase(t, seconds - 0.6, 0.6)  # המעבר לסרטון נעשה ב-xfade; כאן רק עמעום קל
            if fade_out < 1:
                f = Image.blend(Image.new("RGB", f.size), f, 0.4 + 0.6 * fade_out)
            yield f

    _encode(frames(), out, seconds)


def outro(out: Path, logos: list[Image.Image], line: str, colors: dict, seconds: float = 5.0,
          credit: str = "") -> None:
    """credit: קרדיט למוזיקה - שורה קטנה ועמומה בתחתית המסך (תנאי הרישיון), כמעט לא בולטת."""
    credit_font = _font("arial.ttf", 19)
    bg = background(colors["bg_center"], colors["bg_edge"])
    cream, gold = _hex(colors["text"]), _hex(colors["accent"])
    spacing = 2
    if re.search(r"[\u0590-\u05FF]", line):  # עברית/יידיש: גופן עברי וכיוון נכון, בלי ריווח אותיות
        from subtitles import _shape
        font, line, spacing = _font("arialbd.ttf", 46), _shape(line), 0
    else:
        font = _font("georgiab.ttf", 46)
    while font.size > 30 and ImageDraw.Draw(bg).textlength(line, font=font) + spacing * len(line) > 1600:
        font = font.font_variant(size=font.size - 2)
    line_y = 900 if len(logos) > 1 else 820

    def frames():
        for i in range(int(seconds * FPS)):
            t = i / FPS
            f = bg.copy()
            a = _phase(t, 0.3, 1.0)
            if len(logos) == 1:
                _paste_scaled(f, logos[0], W // 2, 470, 420, a, glow=gold)
            else:  # לוגו ראשי גדול, משני מתחתיו
                _paste_scaled(f, logos[0], W // 2, 420, 380, a, glow=gold)
                _paste_scaled(f, logos[1], W // 2, 760, 110, _phase(t, 0.8, 1.0))
            _text(f, line, font, line_y, cream, _phase(t, 1.2, 1.0), spacing=spacing)
            _text(f, credit, credit_font, 1046, cream, 0.38 * _phase(t, 0.6, 0.8))
            fade = _phase(t, seconds - 1.2, 1.2)
            if fade > 0:
                f = Image.blend(f, Image.new("RGB", f.size), fade)
            yield f

    _encode(frames(), out, seconds)
