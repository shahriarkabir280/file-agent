"""Create (or reset) a practice folder with known files, dates and sizes,
so you can check the agent's answers yourself.

    .venv/bin/python make_demo.py
    .venv/bin/python main.py --workspace demo
"""

import os
import shutil
from datetime import date, datetime
from pathlib import Path

DEMO = Path(__file__).resolve().parent / "demo"

TEXT_FILES = {
    "notes.txt": "buy milk\ncall mom\nfinish thesis\n",
    "todo.md": "# Todo\n- submit assignment\n- email supervisor\n",
    "reports/q3_report.txt": "Q3 revenue: 120k\nStatus: draft\n",
    "reports/q4_report.txt": "Q4 revenue: 150k\nStatus: final\n",
    "docs/meeting.md": "# Meeting notes\n- discuss budget for 2027\n- hire a designer\n",
    "old/2024_notes.txt": "notes from last year\n",
}

# name: (modified date, size in bytes)
PDFS = {
    "lecture1.pdf": (date(2026, 3, 10), 50_000),
    "lecture2.pdf": (date(2026, 4, 20), 80_000),
    "syllabus.pdf": (date(2026, 5, 1), 30_000),
    "invoice_nov.pdf": (date(2026, 11, 15), 20_000),
    "thesis_draft.pdf": (None, 3_000_000),  # None = today
}

IMAGES = ["photos/img1.jpg", "photos/img2.png"]

# exact copies, named the way browsers and Finder name them
DUPLICATES = {
    "lecture1 (1).pdf": "lecture1.pdf",
    "photos/img1 copy.jpg": "photos/img1.jpg",
    "reports/q4_report - Copy.txt": "reports/q4_report.txt",
}


def set_date(p: Path, day: date) -> None:
    ts = datetime.combine(day, datetime.min.time()).timestamp() + 12 * 3600
    os.utime(p, (ts, ts))


def main() -> None:
    if DEMO.exists():
        shutil.rmtree(DEMO)
    for name, text in TEXT_FILES.items():
        p = DEMO / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    set_date(DEMO / "old/2024_notes.txt", date(2024, 6, 1))
    for name, (day, size) in PDFS.items():
        p = DEMO / name
        p.write_bytes(b"%PDF-1.4\n" + b"\x00" * size)
        if day:
            set_date(p, day)
    for name in IMAGES:
        p = DEMO / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"\x89PNG\x00\x00" + name.encode() + b"\x00" * 1000)
    for copy, original in DUPLICATES.items():
        shutil.copy2(DEMO / original, DEMO / copy)
    print(f"Demo folder ready: {DEMO}")


if __name__ == "__main__":
    main()
