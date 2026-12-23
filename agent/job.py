"""הגדרות של "הזמנת סרטון" אחת - כל מה שהמשתמש בוחר בכל הפעלה.

כל הפעלה של הסוכן מקבלת קובץ job.json בתיקיית האירוע. הטופס (בהמשך) ימלא אותו.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

# שפות כתוביות נתמכות: קוד -> (שם לתצוגה, כיוון כתיבה)
SUBTITLE_LANGUAGES = {
    "en": ("English", "ltr"),
    "he": ("עברית", "rtl"),
    "yi": ("ייִדיש", "rtl"),
    "none": ("ללא כתוביות", "ltr"),
}

MUSIC_MODES = ("file", "library", "ai")  # קובץ שהעלו / בחירה מהספרייה / ה-AI בוחר או יוצר
STYLES = ("promo", "summary")  # תקציר תדמיתי (קצבי, מוזיקלי) / סיכום תוכן (מבוסס דרשות)


@dataclass
class Job:
    event_title: str                       # כותרת הפתיח
    event_date: str                        # לדוגמה 2026-12-20
    style: str = "promo"                   # סגנון הסרטון
    target_seconds: int = 75               # אורך הסרטון המבוקש
    subtitle_language: str = "en"          # נבחר בכל הפעלה
    event_notes: str = ""                  # מלל חופשי: מה היה, מי דיבר, המסר המרכזי
    logos: list[str] = field(default_factory=list)   # קבצים מספריית הלוגואים
    music_mode: str = "ai"
    music_file: str = ""                   # כש-music_mode == "file"
    music_style: str = ""                  # תיאור חופשי לסגנון, כש-music_mode == "ai"
    vocal_only: bool = False               # מוזיקה ווקאלית בלבד
    colors: list[str] = field(default_factory=list)  # ריק = ה-AI מציע, והמשתמש מאשר
    watermark: bool = True                 # לוגו קטן קבוע בפינה לאורך הסרטון
    watermark_position: str = "top-right"  # top-right / top-left / bottom-right / bottom-left
    outro_line: str = ""                   # משפט סיום מתחת ללוגו (מוצע מהמלל החופשי, מאושר במסך הבדיקה)
    # שורת התאריך בפתיחה: ריק = התאריך הלועזי האוטומטי. אחרת טקסט חופשי (למשל תאריך עברי),
    # date_mode: "replace" = במקום התאריך הלועזי / "add" = שורה נוספת מתחתיו
    date_line: str = ""
    date_mode: str = "replace"
    # מסך הפתיחה: ריק = הלוגו הראשון במרכז. אחרת פריטים זה לצד זה, מימין לשמאל:
    # [{"logo": "<קובץ מספריית הלוגואים>"} | {"text": "ועד חיזוק"}, ...]
    intro_items: list[dict] = field(default_factory=list)
    speed: str = "economy"                 # ניתוח חומר חדש: economy = באץ' בחצי מחיר (המתנה בתור) / fast = מיד
    # חומר שחייב להיכנס לסרטון, לבחירת המשתמש: [{"file": "photos/x.jpg" | "raw/y.mp4", "start": שניות|None, "end": ...}]
    # בסרטון של דרשה עם טווח זמן - הקטע נכנס עם הקול והכתוביות; תמונה / צילום קהל - נכנסים כשוט
    must_include: list[dict] = field(default_factory=list)

    def validate(self) -> None:
        if self.style not in STYLES:
            raise ValueError(f"סגנון לא מוכר: {self.style}")
        if self.subtitle_language not in SUBTITLE_LANGUAGES:
            raise ValueError(f"שפת כתוביות לא נתמכת: {self.subtitle_language}")
        if self.music_mode not in MUSIC_MODES:
            raise ValueError(f"מצב מוזיקה לא מוכר: {self.music_mode}")
        if self.music_mode == "file" and not self.music_file:
            raise ValueError("נבחר קובץ מוזיקה אבל לא צוין קובץ")
        if self.watermark_position not in ("top-right", "top-left", "bottom-right", "bottom-left"):
            raise ValueError(f"מיקום לוגו לא מוכר: {self.watermark_position}")
        if self.date_mode not in ("replace", "add"):
            raise ValueError(f"מצב שורת תאריך לא מוכר: {self.date_mode}")
        if not 30 <= self.target_seconds <= 900:
            raise ValueError("אורך הסרטון צריך להיות בין 30 שניות ל-15 דקות")

    @property
    def text_direction(self) -> str:
        return SUBTITLE_LANGUAGES[self.subtitle_language][1]

    @classmethod
    def load(cls, path: Path) -> "Job":
        job = cls(**json.loads(path.read_text(encoding="utf-8")))
        job.validate()
        return job

    def save(self, path: Path) -> None:
        self.validate()
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")
