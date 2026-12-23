"""מיון אוטומטי של חומר לא מסודר: כל מה שהועתק לתיקיית האירוע (גם תיקיות בתוך תיקיות, גם ZIP
שהורד מגוגל דרייב) ממוין לבד: סרטונים -> raw, תמונות -> photos, הקלטות -> audio.

הקבצים מועברים (לא משוכפלים), כדי לא לתפוס מקום כפול. קובץ ZIP נפתח, ואחרי שהתוכן מוין הוא נמחק.
"""
from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

VIDEO_EXT = {".mp4", ".mov", ".mts", ".m4v", ".avi", ".mkv"}
PHOTO_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".wma", ".amr"}
KNOWN = {"raw", "photos", "audio", "music", "output", "work"}
JUNK = {"desktop.ini", "thumbs.db", ".ds_store"}


def _dest(event_dir: Path, f: Path) -> str | None:
    ext = f.suffix.lower()
    if ext in VIDEO_EXT:
        return "raw"
    if ext in PHOTO_EXT:
        return "photos"
    if ext in AUDIO_EXT:
        return "audio"
    return None


def _print(f: Path) -> tuple:
    """טביעת אצבע מהירה: גודל + המגה הראשון והאחרון (מספיק כדי לזהות אותו קובץ בשם אחר)."""
    size = f.stat().st_size
    with open(f, "rb") as fh:
        head = fh.read(1 << 20)
        fh.seek(max(0, size - (1 << 20)))
        tail = fh.read(1 << 20)
    return size, head, tail


def _duplicate(f: Path, folder: Path) -> Path | None:
    """קובץ זהה שכבר נמצא בתיקייה, גם בשם אחר (דרייב מוסיף לשם '-001' כשמורידים שוב)."""
    if not folder.is_dir():
        return None
    size = f.stat().st_size
    same = [p for p in folder.iterdir() if p.is_file() and p.stat().st_size == size and p != f]
    if not same:
        return None
    mine = _print(f)
    return next((p for p in same if _print(p) == mine), None)


def _move(f: Path, folder: Path, log=print) -> bool:
    """מעביר את הקובץ לתיקייה. מחזיר False אם התברר שזו כפילות של קובץ שכבר שם."""
    folder.mkdir(exist_ok=True)
    dup = _duplicate(f, folder)
    if dup is not None:
        log(f"  {f.name} זהה ל-{dup.name} שכבר קיים - הכפילות נמחקה")
        f.unlink()
        return False
    target = folder / f.name
    k = 1
    while target.exists():  # שם תפוס אבל תוכן אחר - מוסיפים מספר
        target = folder / f"{f.stem}_{k}{f.suffix}"
        k += 1
    shutil.move(str(f), str(target))
    return True


def sort_event(event_dir: Path, log=print) -> dict:
    """ממיין את כל מה שלא נמצא במקומו. מחזיר כמה קבצים עברו לכל תיקייה."""
    counts = {"raw": 0, "photos": 0, "audio": 0}
    unknown, heic = [], 0
    # 1. קבצי ZIP (הורדה של תיקייה מגוגל דרייב) - פותחים לתיקייה זמנית
    for z in list(event_dir.rglob("*.zip")):
        if any(p in KNOWN - {"raw", "photos", "audio"} for p in z.relative_to(event_dir).parts[:-1]):
            continue
        out = event_dir / f"_unzipped_{z.stem}"
        log(f"  פותח קובץ דחוס: {z.name}")
        try:
            with zipfile.ZipFile(z) as zf:
                zf.extractall(out)
            z.unlink()
        except zipfile.BadZipFile:
            log(f"  ⚠ הקובץ {z.name} פגום או לא הורד עד הסוף - דילגתי עליו")
    # 2. כל קובץ שלא במקומו: בשורש האירוע, בתיקיות לא מוכרות, או בתיקייה הלא נכונה
    for f in sorted(p for p in event_dir.rglob("*") if p.is_file()):
        rel = f.relative_to(event_dir)
        top = rel.parts[0] if len(rel.parts) > 1 else ""
        if top in ("music", "output", "work") or rel.name == "job.json":
            continue
        if f.name.lower() in JUNK or f.name.startswith("._"):
            continue
        dest = _dest(event_dir, f)
        if dest is None:
            if f.suffix.lower() in (".heic", ".heif"):
                heic += 1
            elif top not in ("raw", "photos", "audio"):
                unknown.append(rel.as_posix())
            continue
        if top == dest and len(rel.parts) == 2:
            continue  # כבר במקום
        if _move(f, event_dir / dest, log):
            counts[dest] += 1
    # 3. ניקוי תיקיות שהתרוקנו
    for d in sorted((p for p in event_dir.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts)):
        if d.name not in KNOWN and not any(d.iterdir()):
            d.rmdir()
    moved = sum(counts.values())
    if moved:
        log(f"  מיון החומר: {counts['raw']} סרטונים, {counts['photos']} תמונות, {counts['audio']} הקלטות סודרו בתיקיות")
    if heic:
        log(f"  ⚠ {heic} תמונות בפורמט HEIC (אייפון) - הסוכן לא קורא אותן עדיין; אפשר לשמור אותן כ-JPG")
    if unknown:
        log(f"  קבצים שהסוכן לא מכיר והשאיר במקום: {', '.join(unknown[:5])}{' ...' if len(unknown) > 5 else ''}")
    return counts
