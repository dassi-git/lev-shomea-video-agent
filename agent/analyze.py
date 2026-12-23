"""שלב הניתוח המלא לאירוע: מידע טכני -> ניתוח מקומי -> ניתוח ויזואלי -> רגעים מועמדים.

הרצה:  .venv\\Scripts\\python.exe analyze.py <תיקיית האירוע>
תוצאה: work/analysis.json + work/moments_preview.jpg (גיליון תמונות של הרגעים שנבחרו)
"""
from __future__ import annotations

import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import candidates
import signals
import vision
from job import Job
from media import frame_at, list_clips


def run(event_dir: Path) -> dict:
    work = event_dir / "work"
    job_path = event_dir / "job.json"
    job = Job.load(job_path) if job_path.exists() else None
    notes = job.event_notes if job else ""
    vision.USE_BATCH = not (job and job.speed == "fast")

    clips = list_clips(event_dir / "raw")
    report = {"clips": [], "moments": []}

    def one(clip):
        """ניתוח קליפ אחד. כל הקליפים (והתמונות) מנותחים במקביל: רוב הזמן הוא המתנה לתשובות,
        אז במקום לחכות לכל קליפ בתורו - מחכים לכולם יחד. אותן בקשות בדיוק, אותה תוצאה."""
        print(f"== {clip.name} ({clip.duration:.0f}s)", flush=True)
        sig = signals.compute(clip, work / "signals")
        vis = vision.analyze_clip(clip, work / "vision", notes)
        kind = candidates.classify(vis)
        if clip.duration < 2.5:
            kind = "too_short"
        moments = []
        if kind == "speaker":
            moments = verified_speaker_moments(clip, sig, vis, work)
        elif kind == "crowd":
            moments = candidates.crowd_moments(clip, sig, vis)
        print(f"   {clip.name}: סוג {kind}", flush=True)
        return {**clip.to_dict(), "kind": kind}, moments

    import photos  # תמונות סטילס מתיקיית photos - עוד זוויות של הקהל
    with ThreadPoolExecutor(max_workers=min(8, len(clips) + 1)) as pool:
        photo_job = pool.submit(photos.moments, event_dir, notes)
        for info, moments in pool.map(one, clips):  # התוצאות נאספות בסדר הקליפים, כמו קודם
            report["clips"].append(info)
            report["moments"] += moments
        report["moments"] += photo_job.result()

    (work / "analysis.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    preview(event_dir, report, work / "moments_preview.jpg")
    return report


def verified_speaker_moments(clip, sig, vis, work: Path, keep: int = 12) -> list[dict]:
    """בוחרים יותר מועמדים ממה שצריך, ומשאירים רק את אלה שהפנים בהם גלויות (עם מטמון)."""
    cache = work / "vision" / f"{clip.path.stem}.faces.json"
    checked = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    moments = candidates.speaker_moments(clip, sig, vis, max_n=keep * 2)
    todo = [m for m in moments if str(m["start"]) not in checked]
    if todo:
        # שלושה פריימים לכל רגע (התחלה, אמצע, סוף) - הרגע עובר רק אם כולם תקינים
        frames, owners = [], []
        for m in todo:
            for f in (0.2, 0.5, 0.8):
                frames.append(frame_at(clip.path, m["start"] + f * (m["end"] - m["start"]), 480))
                owners.append(str(m["start"]))
        ok = vision.check_faces(vision.anthropic.Anthropic(), frames, batch=True)
        for key in {o for o in owners}:
            checked[key] = all(v for o, v in zip(owners, ok) if o == key)
        cache.write_text(json.dumps(checked), encoding="utf-8")
    passed = [m for m in moments if checked.get(str(m["start"]))]
    rejected = len(moments) - len(passed)
    print(f"   בדיקת פנים: {len(passed)} עברו, {rejected} נפסלו", flush=True)
    return sorted(sorted(passed, key=lambda m: -m["score"])[:keep], key=lambda m: m["start"])


def preview(event_dir: Path, report: dict, out: Path, cols: int = 4) -> None:
    moments = report["moments"]
    if not moments:
        return
    tw, th = 400, 225
    rows = (len(moments) + cols - 1) // cols
    sheet = Image.new("RGB", (tw * cols, (th + 30) * rows), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 18)
    for i, m in enumerate(moments):
        mid = (m["start"] + m["end"]) / 2
        if m.get("src") == "photos":
            import photos
            img = photos.load(event_dir / "photos" / m["clip"]).resize((tw, th))
        else:
            img = Image.open(io.BytesIO(frame_at(event_dir / "raw" / m["clip"], mid, tw))).convert("RGB").resize((tw, th))
        x, y = (i % cols) * tw, (i // cols) * (th + 30)
        sheet.paste(img, (x, y))
        label = f"{m['kind']} {m['clip'][-10:-6]} {m['start']:.0f}-{m['end']:.0f}s  {m['score']:+.2f}"
        draw.text((x + 6, y + th + 5), label, fill=(255, 220, 0), font=font)
    sheet.save(out, quality=85)


if __name__ == "__main__":
    r = run(Path(sys.argv[1]))
    print(f"\n{len(r['moments'])} רגעים מועמדים נשמרו ב-work/analysis.json")
