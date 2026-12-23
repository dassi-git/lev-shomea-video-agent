"""השוואת תמלול עברית: ElevenLabs Scribe מול ivrit.ai (מקומי, חינמי).

הרצה:  .venv\\Scripts\\python.exe tests\\compare_transcription.py <תיקיית קטעי בדיקה>
לכל קובץ wav בתיקייה נוצרים שני קבצי טקסט: <שם>.elevenlabs.txt ו-<שם>.ivrit.txt
"""
import os
import sys
import time
from pathlib import Path

import truststore

truststore.inject_into_ssl()  # שימוש בתעודות של Windows (נדרש מאחורי NetFree)

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

ELEVEN_URL = "https://api.elevenlabs.io/v1/speech-to-text"
ELEVEN_MODELS = ["scribe_v3", "scribe_v2", "scribe_v1"]  # מנסה מהחדש לישן
IVRIT_MODEL = "ivrit-ai/whisper-large-v3-turbo-ct2"


def fmt(sec: float) -> str:
    return f"{int(sec // 60):02d}:{sec % 60:05.2f}"


def transcribe_elevenlabs(wav: Path, language: str | None = None) -> str:
    key = os.environ.get("ELEVENLABS_API_KEY")
    if not key:
        raise RuntimeError("ELEVENLABS_API_KEY חסר בקובץ .env")
    last_err = ""
    for model in ELEVEN_MODELS:
        data = {"model_id": model, "timestamps_granularity": "word"}
        if language:
            data["language_code"] = language
        with wav.open("rb") as f:
            r = requests.post(
                ELEVEN_URL,
                headers={"xi-api-key": key},
                data=data,
                files={"file": (wav.name, f, "audio/wav")},
                timeout=600,
            )
        if r.ok:
            body = r.json()
            detected = f"{body.get('language_code')} ({body.get('language_probability', 0):.2f})"
            words = [w for w in body.get("words", []) if w.get("type") == "word"]
            lines, cur, start = [], [], None
            for w in words:  # שורה כל ~8 שניות, כמו כתובית
                if start is None:
                    start = w["start"]
                cur.append(w["text"])
                if w["end"] - start > 8:
                    lines.append(f"[{fmt(start)}] {' '.join(cur)}")
                    cur, start = [], None
            if cur:
                lines.append(f"[{fmt(start)}] {' '.join(cur)}")
            return f"# model: {model} | language: {detected}\n" + "\n".join(lines)
        last_err = f"{model}: {r.status_code} {r.text[:300]}"
        if r.status_code not in (400, 404, 422):
            break
    raise RuntimeError(last_err)


_ivrit = None


def transcribe_ivrit(wav: Path) -> str:
    global _ivrit
    if _ivrit is None:
        from faster_whisper import WhisperModel
        print("  טוען את מודל ivrit.ai (בפעם הראשונה הוא יורד, כ-1.6GB)...")
        _ivrit = WhisperModel(IVRIT_MODEL, device="cpu", compute_type="int8")
    import wave

    import numpy as np
    # קוראים את ה-wav בעצמנו: גרסת PyAV המותקנת לא תואמת ל-faster-whisper
    with wave.open(str(wav)) as w:
        audio = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0
    segments, _ = _ivrit.transcribe(audio, language="he", vad_filter=True)
    return f"# model: {IVRIT_MODEL}\n" + "\n".join(f"[{fmt(s.start)}] {s.text.strip()}" for s in segments)


def main(folder: Path) -> None:
    for wav in sorted(folder.glob("*.wav")):
        print(f"== {wav.name}")
        runs = (
            ("elevenlabs-auto", lambda p: transcribe_elevenlabs(p)),
            ("elevenlabs-yiddish", lambda p: transcribe_elevenlabs(p, "yid")),
            ("ivrit", transcribe_ivrit),
        )
        for name, fn in runs:
            t0 = time.time()
            try:
                text = fn(wav)
            except Exception as e:  # מדווחים וממשיכים לשירות הבא
                text = f"# ERROR: {e}"
            out = wav.with_suffix(f".{name}.txt")
            out.write_text(text, encoding="utf-8")
            print(f"  {name}: {time.time() - t0:.0f} שניות -> {out.name}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
