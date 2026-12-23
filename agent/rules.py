"""כללים קבועים שהמשתמש לימד את הסוכן ("אל תשתמש בתמונות שרואים בהן מצלמות", "תעדיף ציטוטים קצרים").

נשמרים ב-agent/rules.json ונכנסים לכל החלטה של Claude: בחירת ציטוטים, בחירת תמונות, משפטים על המסך,
כתוביות ומוזיקה - בכל האירועים. הכללים מכוונים בחירות; הם לא משנים את המבנה הטכני של העריכה.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

PATH = Path(__file__).resolve().parent / "rules.json"
MAX_RULES = 60
MAX_LEN = 300


def load() -> list[dict]:
    if not PATH.exists():
        return []
    try:
        return [r for r in json.loads(PATH.read_text(encoding="utf-8")) if r.get("text", "").strip()]
    except (json.JSONDecodeError, AttributeError):
        return []


def save(items: list) -> list[dict]:
    old = {r["text"]: r for r in load()}
    out, seen = [], set()
    for it in items[:MAX_RULES]:
        t = str(it.get("text", it) if isinstance(it, dict) else it).strip()[:MAX_LEN]
        if t and t not in seen:
            seen.add(t)
            out.append(old.get(t) or {"text": t, "added": time.strftime("%Y-%m-%d")})
    PATH.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def add(text: str) -> list[dict]:
    return save(load() + [{"text": text}])


def text() -> str:
    """הכללים כרשימה, להכנסה לבקשות ל-Claude ("" אם אין)."""
    return "\n".join(f"- {r['text']}" for r in load())


def for_prompt() -> str:
    t = text()
    return ("\n\nStanding rules of the organization (written by the user, in Hebrew; follow them in your choices "
            "unless they conflict with the facts):\n" + t + "\n") if t else ""


def key() -> str:
    """טביעת אצבע של הכללים - כדי שבחירות שנשמרו יחושבו מחדש כשהכללים משתנים."""
    t = text()
    return hashlib.sha256(t.encode()).hexdigest()[:12] if t else ""
