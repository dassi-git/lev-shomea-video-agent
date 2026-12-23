"""הרכבת טיוטה: בניית רצף העריכה לפי האורך המבוקש, ורינדור לסרטון אחד.

מבנה הסרטון:
  פתיח -> צילום פתיחה של האולם -> דובר 1 (רגעים + צילומי קהל ביניהם)
  -> צילום דוכן -> דובר 2 (רגעים + צילומי קהל) -> צילום סיום של האולם -> סגיר
צילומי קהל בין רגעי דובר מסתירים את "הקפיצה" בין שני קטעים מאותו צילום - כמו עורך מקצועי.

הרצה:  .venv\\Scripts\\python.exe edit.py <תיקיית האירוע> [שם הקובץ]
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import date
from pathlib import Path

from PIL import Image

import titles
from job import Job
from media import probe

XFADE = 0.4          # אורך מעבר רך בין קטעים
INTRO_S, OUTRO_S = 6.0, 5.0
CUTAWAY_S = 3.0       # אורך צילום קהל בין רגעי דובר
SLOWMO = 0.5          # צילומי קהל ב-60 פריימים מוצגים בהילוך איטי חלק
VF_GRADE = "eq=contrast=1.05:saturation=1.08:gamma=0.98"  # תיקון צבע עדין ואחיד


def plan(event_dir: Path, job: Job) -> list[dict]:
    a = json.loads((event_dir / "work" / "analysis.json").read_text(encoding="utf-8"))
    moments = a["moments"]
    speakers = sorted({m["clip"] for m in moments if m["kind"] == "speaker"})
    crowd = sorted((m for m in moments if m["kind"] == "crowd"), key=lambda m: -m["score"])

    # צילומי קהל: הטוב ביותר לפתיחה, השני לסיום, השאר כ"מעברים"
    opening, closing, cutaways = (crowd[0] if crowd else None), (crowd[1] if len(crowd) > 1 else None), crowd[2:]

    budget = job.target_seconds - INTRO_S - OUTRO_S
    fixed = sum(CUTAWAY_S + 1 for m in (opening, closing) if m)
    per_speaker = {s: sorted([m for m in moments if m["clip"] == s], key=lambda m: -m["score"]) for s in speakers}

    # כמה רגעים לכל דובר: מוסיפים בתורות את הרגע החזק הבא, עד שנגמר הזמן
    chosen = {s: [] for s in speakers}
    used = fixed
    added = True
    while added:
        added = False
        for s in speakers:
            pool = per_speaker[s]
            if len(chosen[s]) < len(pool):
                m = pool[len(chosen[s])]
                cost = (m["end"] - m["start"]) - XFADE
                if len(chosen[s]) % 2 == 1:  # צילום קהל אחרי כל שני רגעים
                    cost += CUTAWAY_S - XFADE
                if used + cost <= budget:
                    chosen[s].append(m)
                    used += cost
                    added = True

    seq: list[dict] = [{"type": "intro", "dur": INTRO_S}]
    if opening:
        seq.append(_crowd(opening, CUTAWAY_S + 1))
    cut_i = 0
    for s in speakers:
        for k, m in enumerate(sorted(chosen[s], key=lambda m: m["start"])):  # לפי סדר הדברים
            if k > 0 and k % 2 == 0 and cutaways:
                seq.append(_crowd(cutaways[cut_i % len(cutaways)], CUTAWAY_S))
                cut_i += 1
            seq.append({"type": "speaker", "clip": m["clip"], "start": m["start"],
                        "dur": round(m["end"] - m["start"], 2), "note": m["note"]})
        if s != speakers[-1] and cutaways:
            seq.append(_crowd(cutaways[cut_i % len(cutaways)], CUTAWAY_S))
            cut_i += 1
    if closing:
        seq.append(_crowd(closing, CUTAWAY_S + 1))
    seq.append({"type": "outro", "dur": OUTRO_S})
    return seq


def _crowd(m: dict, dur: float) -> dict:
    return {"type": "crowd", "clip": m["clip"], "start": m["start"], "dur": dur, "note": m["note"]}


def render_segment(seg: dict, raw: Path, out: Path) -> None:
    src = raw / seg["clip"]
    info = probe(src)
    fit = "scale=1920:1080:force_original_aspect_ratio=increase:flags=lanczos,crop=1920:1080"
    rate = f"fps={titles.FPS_NUM}/{titles.FPS_DEN}"
    if seg["type"] == "speaker":
        vf = f"{fit},{VF_GRADE},{rate},format=yuv420p"
        fade = f"afade=t=in:d=0.15,afade=t=out:st={seg['dur'] - 0.3}:d=0.3"
        cmd = ["ffmpeg", "-v", "error", "-y", "-ss", str(seg["start"]), "-t", str(seg["dur"]), "-i", str(src)]
        if seg.get("audio"):  # קול נקי מהקלטה נפרדת (מיקרופון על הדובר), מסונכרן לתמונה
            cmd += ["-ss", str(seg["audio"]["start"]), "-t", str(seg["dur"]), "-i", str(raw.parent / seg["audio"]["file"]),
                    "-map", "0:v:0", "-map", "1:a:0"]
            af = f"highpass=f=80,afftdn=nr=6,loudnorm=I=-16:TP=-1.5:LRA=11,{fade}"
        else:
            af = f"highpass=f=80,afftdn=nr=12,loudnorm=I=-16:TP=-1.5:LRA=11,{fade}"
        cmd += ["-vf", vf, "-af", af]
    else:
        slow = SLOWMO if info.fps > 45 else 1.0
        src_dur = seg["dur"] * slow
        vf = f"trim=0:{src_dur},setpts=(PTS-STARTPTS)/{slow},{fit},{VF_GRADE},{rate},format=yuv420p"
        # שמע האולם במהירות רגילה ובעוצמה נמוכה - אווירה, לא דיבור
        af = f"atrim=0:{seg['dur']},asetpts=PTS-STARTPTS,volume=0.25,afade=t=in:d=0.4,afade=t=out:st={seg['dur'] - 0.5}:d=0.5"
        cmd = ["ffmpeg", "-v", "error", "-y", "-ss", str(seg["start"]), "-t", str(seg["dur"] + 1), "-i", str(src),
               "-vf", vf, "-af", af, "-t", str(seg["dur"])]
    cmd += ["-r", f"{titles.FPS_NUM}/{titles.FPS_DEN}", "-c:v", "libx264", "-preset", "medium", "-crf", "17",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", str(out)]
    subprocess.run(cmd, check=True)


def join(parts: list[Path], durations: list[float], out: Path) -> None:
    """מחבר את כל הקטעים עם מעברים רכים (xfade לתמונה, acrossfade לשמע)."""
    inputs = []
    for p in parts:
        inputs += ["-i", str(p)]
    vf, af = [], []
    v_prev, a_prev, offset = "[0:v]", "[0:a]", 0.0
    for i in range(1, len(parts)):
        offset += durations[i - 1] - XFADE
        vf.append(f"{v_prev}[{i}:v]xfade=transition=fade:duration={XFADE}:offset={offset:.3f}[v{i}]")
        af.append(f"{a_prev}[{i}:a]acrossfade=d={XFADE}[a{i}]")
        v_prev, a_prev = f"[v{i}]", f"[a{i}]"
    graph = ";".join(vf + af) + f";{a_prev}loudnorm=I=-16:TP=-1.5:LRA=11[aout]"
    subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", graph,
                    "-map", v_prev, "-map", "[aout]", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                    "-movflags", "+faststart", str(out)], check=True)


def brand_colors(lib: dict) -> dict:
    """צבעי ברירת מחדל מהלוגו הראשי (הסוכן יציע אותם למשתמש לאישור בהמשך)."""
    return {"bg_center": "#0a5a4b", "bg_edge": "#012a24", "accent": "#c9a55c", "text": "#f3e6cc"}


def render(event_dir: Path, out_name: str = "draft_v1.mp4") -> Path:
    job = Job.load(event_dir / "job.json")
    root = event_dir.parent.parent
    lib_dir = root / "brand" / "logos" / "ready"
    lib = json.loads((lib_dir / "library.json").read_text(encoding="utf-8"))
    colors = brand_colors(lib)
    logos = [Image.open(lib_dir / f).convert("RGBA") for f in job.logos]
    light = {e["file"]: e.get("light_variant") for e in lib.values()}
    # על רקע כהה משתמשים בגרסה הבהירה של לוגו חד-צבעי
    logos_dark_bg = [Image.open(lib_dir / (light.get(f) or f)).convert("RGBA") for f in job.logos]

    seq = plan(event_dir, job)
    tmp = event_dir / "work" / "segments"
    tmp.mkdir(parents=True, exist_ok=True)
    (event_dir / "work" / "edit_plan.json").write_text(json.dumps(seq, ensure_ascii=False, indent=1), encoding="utf-8")

    d = date.fromisoformat(job.event_date)
    subtitle = d.strftime("%B %d, %Y").replace(" 0", " ")
    parts, durs = [], []
    for i, seg in enumerate(seq):
        p = tmp / f"{i:02d}_{seg['type']}.mp4"
        print(f"  [{i + 1}/{len(seq)}] {seg['type']} {seg.get('clip', '')} {seg['dur']}s", flush=True)
        if seg["type"] == "intro":
            titles.intro(p, logos[0], job.event_title or "Lev Shomea", subtitle, colors, seg["dur"])
        elif seg["type"] == "outro":
            titles.outro(p, logos_dark_bg, "", colors, seg["dur"])
        else:
            render_segment(seg, event_dir / "raw", p)
        parts.append(p)
        durs.append(seg["dur"])

    out = event_dir / "output" / out_name
    print("  מחבר את כל הקטעים...", flush=True)
    join(parts, durs, out)
    return out


if __name__ == "__main__":
    ev = Path(sys.argv[1])
    path = render(ev, sys.argv[2] if len(sys.argv) > 2 else "draft_v1.mp4")
    print(f"\nהטיוטה מוכנה: {path} ({probe(path).duration:.0f} שניות)")
