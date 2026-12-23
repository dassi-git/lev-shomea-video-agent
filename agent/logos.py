"""ספריית לוגואים: כל לוגו מעובד פעם אחת בלבד.

לכל קובץ לוגו:
1. מחשבים "טביעת אצבע" (SHA-256) של התוכן. אם הלוגו כבר בספרייה - מדלגים.
2. PDF/SVG וקטורי - מרנדרים ברזולוציה גבוהה עם רקע שקוף.
3. תמונה שכבר שקופה - נשמרת כמו שהיא (אחרי חיתוך שוליים).
4. תמונה עם רקע - מסירים את הרקע מהפינות פנימה, ומסמנים לבדיקה אנושית.
5. שולפים את הצבעים הדומיננטיים של הלוגו (להצעת צבעים לסרטון).

הרצה:  .venv\\Scripts\\python.exe logos.py <תיקיית לוגואים מקוריים> <תיקיית הספרייה>
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

TARGET_WIDTH = 3000          # מספיק לפתיח במסך מלא ב-4K
BG_TOLERANCE = 40            # כמה רחוק מצבע הרקע עדיין נחשב רקע
SENTINEL = (1, 254, 3)       # צבע זמני לסימון הרקע במילוי
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def has_transparency(img: Image.Image) -> bool:
    if img.mode != "RGBA":
        return False
    alpha = np.asarray(img.getchannel("A"))
    return bool((alpha < 250).mean() > 0.01)  # לפחות 1% מהפיקסלים שקופים


def render_pdf(path: Path) -> Image.Image:
    import pymupdf

    page = pymupdf.open(path)[0]
    zoom = TARGET_WIDTH / page.rect.width
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=True)
    return Image.frombytes("RGBA", (pix.width, pix.height), pix.samples)


def remove_background(img: Image.Image) -> Image.Image:
    """מסיר רקע אחיד שמחובר לשולי התמונה (מילוי מכל פינה)."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    for corner in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
        if rgb.getpixel(corner) != SENTINEL:
            ImageDraw.floodfill(rgb, corner, SENTINEL, thresh=BG_TOLERANCE)
    arr = np.asarray(rgb)
    bg = np.all(arr == SENTINEL, axis=-1)
    out = np.dstack([np.asarray(img.convert("RGB")), np.where(bg, 0, 255).astype(np.uint8)])
    return Image.fromarray(out, "RGBA")


def trim(img: Image.Image, pad_ratio: float = 0.02) -> Image.Image:
    bbox = img.getchannel("A").point(lambda a: 255 if a > 10 else 0).getbbox()
    if not bbox:
        return img
    pad = int(max(img.size) * pad_ratio)
    l, t, r, b = bbox
    return img.crop((max(l - pad, 0), max(t - pad, 0), min(r + pad, img.width), min(b + pad, img.height)))


def palette(img: Image.Image, n: int = 6) -> list[dict]:
    """הצבעים הדומיננטיים בחלקים הנראים של הלוגו, מהנפוץ לנדיר."""
    small = img.copy()
    small.thumbnail((300, 300))
    arr = np.asarray(small)
    opaque = arr[arr[..., 3] > 200][:, :3]
    if len(opaque) == 0:
        return []
    k = 24  # מפרקים להרבה גוונים, ואז מאחדים גוונים קרובים לצבע אחד
    q = Image.fromarray(opaque.reshape(-1, 1, 3)).quantize(colors=k, method=Image.Quantize.MEDIANCUT)
    pal = q.getpalette()
    total = len(opaque)
    clusters: list[list] = []  # [משקל, סכום RGB משוקלל]
    for count, i in sorted(q.getcolors(), reverse=True):
        rgb = np.array(pal[i * 3 : i * 3 + 3], float)
        for c in clusters:
            if np.linalg.norm(c[1] / c[0] - rgb) < 60:
                c[0] += count
                c[1] += rgb * count
                break
        else:
            clusters.append([count, rgb * count])
    clusters.sort(key=lambda c: -c[0])
    return [
        {"hex": "#{:02x}{:02x}{:02x}".format(*(c[1] / c[0]).round().astype(int)), "share": round(c[0] / total, 3)}
        for c in clusters[:n]
        if c[0] / total >= 0.005  # מתעלמים משאריות של החלקת קצוות
    ]


def _luminance(hex_color: str) -> float:
    r, g, b = (int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def process(src: Path, lib_dir: Path, index: dict) -> dict:
    digest = file_hash(src)
    entry = index.get(digest)
    if entry and (lib_dir / entry["file"]).exists():
        return {**entry, "status": "skipped (already in library)"}

    ext = src.suffix.lower()
    needs_review = False
    if ext == ".pdf":
        img = render_pdf(src)
        if has_transparency(img):
            method = "vector-render"
        else:  # PDF עם רקע מצויר בתוכו
            img, method, needs_review = remove_background(img), "vector-render+bg-removal", True
    elif ext in IMAGE_EXT:
        img = Image.open(src)
        img = img.convert("RGBA")
        if has_transparency(img):
            method = "already-transparent"
        else:
            img, method, needs_review = remove_background(img), "bg-removal", True
        if img.width < 1000:
            needs_review = True  # רזולוציה נמוכה מדי לפתיח במסך מלא
    else:
        raise ValueError(f"סוג קובץ לא נתמך: {src.name}")

    img = trim(img)
    out_name = f"{src.stem}.png"
    img.save(lib_dir / out_name, optimize=True)
    colors = palette(img)

    # לוגו חד-צבעי כהה כמעט לא נראה על רקע כהה: מכינים גם גרסה בהירה
    light_name = None
    if len(colors) == 1 and _luminance(colors[0]["hex"]) < 0.35:
        light_name = f"{src.stem}.light.png"
        alpha = img.getchannel("A")
        Image.merge("RGBA", (*Image.new("RGB", img.size, (255, 255, 255)).split(), alpha)).save(
            lib_dir / light_name, optimize=True
        )

    entry = {
        "file": out_name,
        "light_variant": light_name,
        "source": src.name,
        "method": method,
        "size": list(img.size),
        "needs_review": needs_review,
        "colors": colors,
        "added": datetime.now().isoformat(timespec="seconds"),
    }
    index[digest] = entry
    return {**entry, "status": "processed"}


def main(src_dir: Path, lib_dir: Path) -> None:
    lib_dir.mkdir(parents=True, exist_ok=True)
    index_path = lib_dir / "library.json"
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}
    for src in sorted(src_dir.iterdir()):
        if src.is_file():
            r = process(src, lib_dir, index)
            colors = " ".join(c["hex"] for c in r["colors"])
            print(f"{src.name}: {r['status']} | {r['method']} | {r['size']} | review={r['needs_review']} | {colors}")
    index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
