"""זיהוי קצב במוזיקה (ביטים), כדי שהחיתוכים בין השוטים ייפלו בדיוק על הקצב.

שיטה (בלי ספריות נוספות): מעטפת "התפרצויות" (spectral flux) -> טמפו לפי אוטוקורלציה
(עם העדפה רכה לטווח 80-140 BPM) -> מיקום הביט הראשון לפי ההתאמה הטובה ביותר.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

import media  # noqa: F401  (ffmpeg ב-PATH)

SR, HOP, WIN = 22050, 512, 2048


def _onset_envelope(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    n = 1 + (len(x) - WIN) // HOP
    if n < 10:
        return np.zeros(1)
    idx = np.arange(WIN)[None, :] + HOP * np.arange(n)[:, None]
    spec = np.log1p(10 * np.abs(np.fft.rfft(x[idx] * np.hanning(WIN), axis=1)))
    flux = np.maximum(0, np.diff(spec, axis=0)).sum(axis=1)
    flux -= np.convolve(flux, np.ones(16) / 16, mode="same")  # מסיר מגמה איטית
    flux = np.maximum(flux, 0)
    return flux / (flux.max() + 1e-9)


def detect(path: Path) -> tuple[float, np.ndarray]:
    """(BPM, זמני הביטים בשניות)."""
    env = _onset_envelope(path)
    if len(env) < 100:
        return 0.0, np.array([])
    fps = SR / HOP
    lags = np.arange(int(fps * 60 / 180), int(fps * 60 / 70) + 1)
    ac = np.array([np.dot(env[:-l], env[l:]) for l in lags])
    bpm = 60 * fps / lags
    prior = np.exp(-0.5 * (np.log2(bpm / 110)) ** 2 / 0.5 ** 2)
    best = int(np.argmax(ac * prior))
    lag = float(lags[best])
    if 0 < best < len(ac) - 1:  # דיוק תת-פריים
        a, b, c = ac[best - 1], ac[best], ac[best + 1]
        lag += 0.5 * (a - c) / (a - 2 * b + c + 1e-12)
    phases = np.arange(int(lag))
    score = [env[np.round(np.arange(p, len(env), lag)).astype(int).clip(0, len(env) - 1)].sum() for p in phases]
    first = phases[int(np.argmax(score))]
    beats = np.arange(first, len(env), lag) / fps
    return round(60 * fps / lag, 1), beats


def snap(seq: list[dict], beats: np.ndarray, fps: float, max_shift: float = 0.4, min_shot: float = 1.8) -> int:
    """מזיז חיתוכים חדים בין שוטים קצביים אל הביט הקרוב (משנה את אורך השוט שלפני החיתוך).

    רק חיתוך חד (מעבר של פריים אחד) בין שני שוטי "move"; ציטוטים, פתיח וסגיר לא זזים.
    מחזיר כמה חיתוכים הוזזו.
    """
    if len(beats) < 4:
        return 0
    moved, start = 0, 0.0
    for i in range(1, len(seq)):
        start += seq[i - 1]["dur"] - seq[i]["into"]
        prev, cur = seq[i - 1], seq[i]
        if cur["into"] > 0.1 or prev["type"] != "move" or cur["type"] != "move" or i == 1:
            continue
        target = beats[np.argmin(np.abs(beats - start))]
        delta = float(target - start)
        if abs(delta) > max_shift or prev["dur"] + delta < min_shot:
            continue
        new = round((prev["dur"] + delta) * fps) / fps
        start += new - prev["dur"]
        prev["dur"] = round(new, 4)
        moved += 1
    return moved
