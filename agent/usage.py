"""מונה עלויות: כל קריאה ל-Claude נרשמת כאן, ובסוף ההרצה מוצג כמה היא עלתה בפועל.

המחירים לפי מחירון Anthropic ל-Claude Opus 5.5 (דולר למיליון טוקנים).
קריאות בבאץ' (Batch API) עולות חצי.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path

PRICE_IN, PRICE_OUT, PRICE_CACHE_READ = 4.0, 20.0, 0.2  # $ / 1M tokens

_lock = threading.Lock()
_total = {"calls": 0, "input": 0, "output": 0, "usd": 0.0}


def add(usage, batch: bool = False, what: str = "") -> None:
    if usage is None:
        return
    i = getattr(usage, "input_tokens", 0) or 0
    o = getattr(usage, "output_tokens", 0) or 0
    c = getattr(usage, "cache_read_input_tokens", 0) or 0
    usd = (i * PRICE_IN + o * PRICE_OUT + c * PRICE_CACHE_READ) / 1e6
    if batch:
        usd /= 2
    with _lock:
        _total["calls"] += 1
        _total["input"] += i + c
        _total["output"] += o
        _total["usd"] += usd


def reset() -> None:
    with _lock:
        _total.update(calls=0, input=0, output=0, usd=0.0)


def summary() -> dict:
    with _lock:
        return dict(_total)


def save(event_dir: Path, label: str) -> dict:
    """מוסיף שורה ל-work/costs.json של האירוע ומחזיר את הסיכום."""
    s = summary()
    path = event_dir / "work" / "costs.json"
    log = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    log.append({"time": datetime.now().isoformat(timespec="seconds"), "stage": label, **s})
    path.write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    return s
