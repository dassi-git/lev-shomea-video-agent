"""תנועות מצלמה וירטואליות: התקרבות, התרחקות ותזוזה, מחושבות פריים-פריים בדיוק של תת-פיקסל.

עובדים מהרזולוציה המקורית (2.7K / 4K), ולכן אפשר להתקרב בלי לאבד חדות בסרטון של 1080p.
הילוך איטי: מקור של 60 פריימים מוצג לאט, וכל פריים במוצא הוא פריים אמיתי (לא משוכפל).
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from media import probe
from titles import FPS, FPS_DEN, FPS_NUM, H, W


def _ease_in_out(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def _source_frames(path: Path, start: float, seconds: float, width: int, height: int):
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{seconds + 0.5:.3f}", "-i", str(path),
           "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    # stderr מושתק: כשמפסיקים לקרוא מוקדם ffmpeg מדווח "Broken pipe", וזה צפוי
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=width * height * 3 * 2)
    size = width * height * 3
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                return
            yield np.frombuffer(buf, np.uint8).reshape(height, width, 3)
    finally:
        proc.stdout.close()
        proc.wait()


def render_move(src: Path, start: float, out_seconds: float, out: Path,
                zoom=(1.0, 1.0), focus=((0.5, 0.5), (0.5, 0.5)), slow: float = 1.0, grade: str = "") -> None:
    """
    zoom:  (התחלה, סוף) - 1.0 = כל הפריים, 1.6 = התקרבות פי 1.6.
    focus: נקודת המרכז (x, y) כחלק מהפריים, בהתחלה ובסוף - מאפשר גם תזוזה.
    slow:  0.5 = חצי מהירות (לצילומי 60 פריימים).
    src יכול להיות גם תמונת סטילס - אז התנועה נעשית על התמונה (כמו "קן ברנס").
    """
    still = src.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
    if still:
        import photos
        pic = photos.load(src)
        pic.thumbnail((3840, 3840))  # מספיק לחדות מלאה גם בהתקרבות, ומהיר יותר
        sw, sh = pic.size
        info = None
    else:
        info = probe(src)
        sw, sh = info.width, info.height
    src_seconds = out_seconds * slow
    n_out = int(round(out_seconds * FPS))

    enc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
         "-r", f"{FPS_NUM}/{FPS_DEN}", "-i", "-",
         "-f", "lavfi", "-t", f"{out_seconds + 0.2:.3f}", "-i", "anullsrc=r=48000:cl=stereo",
         "-vf", (grade + "," if grade else "") + "format=yuv420p", "-frames:v", str(n_out),
         "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-c:a", "aac", "-b:a", "192k",
         "-t", f"{n_out / FPS:.4f}", str(out)],
        stdin=subprocess.PIPE,
    )
    if still:
        frames, cur, cur_idx = iter(()), np.asarray(pic), 0
    else:
        frames = _source_frames(src, start, src_seconds, sw, sh)
        cur, cur_idx = next(frames), 0
    base = max(W / sw, H / sh)  # קנה מידה שממלא את המסך (חותך שוליים אם היחס שונה)
    for i in range(n_out):
        want = 0 if still else int(round(i / FPS * slow * info.fps))  # איזה פריים מקור מתאים לרגע הזה
        while cur_idx < want:
            try:
                cur, cur_idx = next(frames), cur_idx + 1
            except StopIteration:
                break
        p = _ease_in_out(i / max(1, n_out - 1))
        z = zoom[0] + (zoom[1] - zoom[0]) * p
        fx = focus[0][0] + (focus[1][0] - focus[0][0]) * p
        fy = focus[0][1] + (focus[1][1] - focus[0][1]) * p
        scale = base * z
        vw, vh = W / scale, H / scale  # גודל החלון במקור
        cx = min(max(fx * sw, vw / 2), sw - vw / 2)  # לא לצאת מגבולות הפריים
        cy = min(max(fy * sh, vh / 2), sh - vh / 2)
        x0, y0 = cx - vw / 2, cy - vh / 2
        img = Image.fromarray(cur).transform(
            (W, H), Image.AFFINE, (1 / scale, 0, x0, 0, 1 / scale, y0), resample=Image.BICUBIC
        )
        enc.stdin.write(img.tobytes())
    enc.stdin.close()
    if not still:
        frames.close()
    if enc.wait() != 0:
        raise RuntimeError(f"רינדור תנועה נכשל: {out.name}")
