"""מוזיקה לסרטון: הסוכן מחליט על הסגנון ומחבר מוזיקה מקורית באורך המדויק של הסרטון.

1. Claude כותב הנחיה למוזיקה לפי האירוע (מלל חופשי, מה שרואים בחומר, סגנון שהמשתמש ביקש).
2. ElevenLabs מחבר מוזיקה כלית בלבד (force_instrumental) - בלי שירה כלל.
3. התוצאה נשמרת במטמון לפי ההנחיה, כדי לא לשלם פעמיים על אותה מוזיקה.

הערה: ברישיון החינמי של ElevenLabs המוזיקה מותרת לבדיקות בלבד; להפצה צריך מסלול בתשלום.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

import truststore

truststore.inject_into_ssl()

import anthropic

import usage
import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

MUSIC_URL = "https://api.elevenlabs.io/v1/music"
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}


class NetFreeBlocked(RuntimeError):
    """הסינון (נטפרי) חסם את יצירת המוזיקה. block_url = דף החסימה, שבו אפשר לשלוח בקשת פתיחה."""

    def __init__(self, block_url: str):
        self.block_url = block_url
        super().__init__(
            "נטפרי חסם את יצירת המוזיקה.\n"
            f"  לשליחת בקשת פתיחה לנטפרי, פתחו את הקישור ולחצו 'בקשת פתיחה':\n  {block_url}\n"
            f"  כתובת לבקשה: {MUSIC_URL}\n"
            "  הסבר מוצע: ממשק ליצירת מוזיקת רקע כלית לסרטוני אירועים של ארגון."
        )


def pick_from_folder(folder: Path) -> Path | None:
    """קובץ מוזיקה מתיקייה (ספרייה או קובץ שהמשתמש העלה). כרגע: הראשון לפי שם."""
    if not folder.is_dir():
        return None
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in AUDIO_EXT)
    return files[0] if files else None
MODEL = "claude-opus-5-5"

BRIEF_SYSTEM = (
    "You are the music supervisor for short promotional recap videos of a Torah-observant community "
    "organization's events. Write one music generation prompt (English, max 60 words) for an "
    "instrumental-only track. The music must feel dignified, warm and uplifting, in the spirit of "
    "Jewish orchestral / heimish instrumental music (strings, piano, light percussion, clarinet or "
    "violin leads are welcome). Avoid pop, rock, EDM, hip-hop, club beats, church organ or any "
    "liturgical style of other religions. Describe tempo (BPM), instrumentation, mood and the "
    "energy arc over time so it fits the edit timeline you are given. Reply with only the prompt."
)


def write_brief(duration: float, quotes: list[tuple[float, float]], event_notes: str, user_style: str,
                shot_notes: list[str]) -> str:
    timeline = ", ".join(f"spoken quote {a:.0f}-{b:.0f}s (music should be soft there)" for a, b in quotes)
    req = (
        f"Video length: {duration:.0f} seconds. Opening title for the first 4 seconds, then a reveal of a "
        f"packed hall, then rhythmic cuts between speakers and crowd. {timeline}. Ends on a wide shot and logo.\n"
        f"What the footage shows: {'; '.join(shot_notes[:12])}\n"
    )
    if event_notes:
        req += f"About the event (from the organizers): {event_notes}\n"
    if user_style:
        req += f"Requested music style (from the user, takes priority): {user_style}\n"
    client = anthropic.Anthropic()
    with client.beta.messages.stream(
        model=MODEL, max_tokens=16000, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        system=BRIEF_SYSTEM, output_config={"effort": "low"},
        messages=[{"role": "user", "content": req}],
    ) as s:
        resp = s.get_final_message()
        usage.add(resp.usage)
    return "".join(b.text for b in resp.content if b.type == "text").strip().strip('"')


def compose(prompt: str, seconds: float, cache_dir: Path) -> Path:
    key = os.environ.get("ELEVENLABS_API_KEY")
    if not key:
        raise RuntimeError("ELEVENLABS_API_KEY חסר בקובץ .env")
    length_ms = int(round(seconds * 1000))
    digest = hashlib.sha256(f"{prompt}|{length_ms}".encode()).hexdigest()[:16]
    out = cache_dir / f"music_{digest}.mp3"
    if out.exists():
        return out
    for attempt in range(4):  # עומס זמני אצל ElevenLabs (429/5xx) - מנסים שוב
        r = requests.post(
            MUSIC_URL,
            headers={"xi-api-key": key, "Content-Type": "application/json"},
            params={"output_format": "mp3_44100_192"},
            json={"prompt": prompt, "music_length_ms": length_ms, "force_instrumental": True},
            timeout=600,
        )
        if r.status_code not in (429, 500, 502, 503, 504) or attempt == 3:
            break
        print(f"  שירות המוזיקה עמוס, מנסה שוב בעוד {20 * (attempt + 1)} שניות...", flush=True)
        time.sleep(20 * (attempt + 1))
    if r.status_code == 418 and "netfree" in r.text.lower():
        m = re.search(r'src="(//netfree\.link/block/[^"]+)"', r.text)
        raise NetFreeBlocked("https:" + m.group(1) if m else "https://netfree.link")
    if r.status_code in (401, 403):
        raise PermissionError(
            "ElevenLabs סירב (הרשאה). צריך לאפשר 'מוזיקה' במפתח ה-API, או ליצור מפתח עם הרשאה זו. "
            f"פרטים: {r.text[:300]}"
        )
    if not r.ok:
        raise RuntimeError(f"יצירת מוזיקה נכשלה: {r.status_code} {r.text[:300]}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    out.write_bytes(r.content)
    (cache_dir / f"music_{digest}.json").write_text(
        json.dumps({"prompt": prompt, "length_ms": length_ms}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return out
