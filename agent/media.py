"""כלים בסיסיים לקבצי וידאו: מידע טכני, זמן צילום, ושליפת פריימים ושמע דרך ffmpeg."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".mts"}


def _ensure_ffmpeg_on_path() -> None:
    """winget מוסיף את ffmpeg ל-PATH רק לחלונות חדשים; מוסיפים אותו לתהליך הנוכחי."""
    if shutil.which("ffmpeg"):
        return
    for root in Path(os.environ.get("LOCALAPPDATA", "")).glob("Microsoft/WinGet/Packages/Gyan.FFmpeg*/*/bin"):
        os.environ["PATH"] += os.pathsep + str(root)
        return


_ensure_ffmpeg_on_path()


@dataclass
class Clip:
    path: Path
    duration: float
    width: int
    height: int
    fps: float
    has_audio: bool
    started_at: datetime | None   # שעת תחילת הצילום, לסנכרון בין מצלמות

    @property
    def name(self) -> str:
        return self.path.name

    def to_dict(self) -> dict:
        return {
            "file": self.name, "duration": round(self.duration, 2), "resolution": f"{self.width}x{self.height}",
            "fps": round(self.fps, 3), "has_audio": self.has_audio,
            "started_at": self.started_at.isoformat() if self.started_at else None,
        }


def probe(path: Path) -> Clip:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
        capture_output=True, text=True, check=True, encoding="utf-8",
    ).stdout
    info = json.loads(out)
    # הזרם הראשי הוא הווידאו הגדול ביותר (מצלמות DJI מצרפות גם תמונה ממוזערת קטנה)
    videos = [s for s in info["streams"] if s["codec_type"] == "video" and s.get("codec_name") != "mjpeg"]
    v = max(videos, key=lambda s: s.get("width", 0) * s.get("height", 0))
    num, den = v.get("r_frame_rate", "0/1").split("/")
    return Clip(
        path=path,
        duration=float(info["format"]["duration"]),
        width=int(v["width"]), height=int(v["height"]),
        fps=float(num) / float(den or 1),
        has_audio=any(s["codec_type"] == "audio" for s in info["streams"]),
        started_at=_start_time(path, info),
    )


def _start_time(path: Path, info: dict) -> datetime | None:
    m = re.search(r"(20\d{6})_?(\d{6})", path.stem)  # DJI_20261220220554 / IMG_20261220_220554
    if m:
        return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
    tag = info["format"].get("tags", {}).get("creation_time")
    if tag:
        return datetime.fromisoformat(tag.replace("Z", "+00:00")).replace(tzinfo=None)
    return None


def list_clips(folder: Path) -> list[Clip]:
    files = [p for p in sorted(folder.iterdir()) if p.suffix.lower() in VIDEO_EXT]
    return [probe(p) for p in files]


def gray_frames(path: Path, fps: float, width: int = 320, height: int = 180):
    """מחזיר פריימים מוקטנים בגווני אפור, fps פריימים לשנייה (גנרטור)."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0",
           "-vf", f"fps={fps},scale={width}:{height},format=gray", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = width * height
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(height, width)
    finally:
        proc.stdout.close()
        proc.wait()


def audio_mono(path: Path, rate: int = 8000) -> np.ndarray:
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(rate), "-f", "s16le", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(out, np.int16).astype(np.float32) / 32768.0


def frame_at(path: Path, t: float, width: int = 640) -> bytes:
    """פריים בודד כ-JPEG בזמן t."""
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", str(path), "-frames:v", "1",
         "-vf", f"scale={width}:-2", "-f", "image2", "-c:v", "mjpeg", "-q:v", "3", "-"],
        capture_output=True, check=True,
    ).stdout
