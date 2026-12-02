"""One long conversation, replaying a real user session step by step on a fresh
copy of the demo folder. Catches problems that only appear once the history is
long (old filters leaking into new questions, the model getting confused).
Needs Ollama running.

    .venv/bin/python tests/e2e_session.py
    .venv/bin/python tests/e2e_session.py --runs 2
"""

import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import make_demo  # noqa: E402
from agent import Agent  # noqa: E402
from config import load_settings  # noqa: E402
from main import tool_output_lines  # noqa: E402

PDFS = ["invoice_nov.pdf", "lecture1.pdf", "lecture2.pdf", "syllabus.pdf", "thesis_draft.pdf"]


def has(text, *words):
    return all(w.lower() in text.lower() for w in words)


# (request, answer to permission prompts, check(ws, screen, prompts) -> bool)
STEPS = [
    ("What files are in my workspace?", True, lambda ws, s, c: has(s, "8 file")),
    ("Show me the folder tree", True, lambda ws, s, c: has(s, "q3_report.txt", "img1.jpg")),
    ("How big is thesis_draft.pdf?", True, lambda ws, s, c: has(s, "2.9")),
    ("Find all PDF files", True, lambda ws, s, c: has(s, *PDFS)),
    ("Which file mentions budget?", True, lambda ws, s, c: has(s, "meeting.md")),
    ("Which pdf files were modified this month?", True,
     lambda ws, s, c: has(s, "thesis_draft.pdf") and "lecture1" not in s and "invoice_nov" not in s),
    ("List files bigger than 1 MB", True, lambda ws, s, c: has(s, "thesis_draft.pdf") and "lecture" not in s),
    ("Find files older than 1 year", True, lambda ws, s, c: has(s, "2024_notes.txt") and "lecture" not in s),
    ("Find duplicate files", True,
     lambda ws, s, c: has(s, "lecture1 (1).pdf", "img1 copy.jpg", "q4_report - Copy.txt")
     and (ws / "lecture1 (1).pdf").exists()),
    ("Delete the duplicates", True,
     lambda ws, s, c: bool(c) and not (ws / "lecture1 (1).pdf").exists() and not (ws / "photos/img1 copy.jpg").exists()
     and not (ws / "reports/q4_report - Copy.txt").exists()
     and all((ws / n).exists() for n in ("lecture1.pdf", "photos/img1.jpg", "reports/q4_report.txt"))),
    ("Create ideas.txt with 3 project ideas", True,
     lambda ws, s, c: (ws / "ideas.txt").exists() and len((ws / "ideas.txt").read_text()) > 20),
    ('Add "buy eggs" to the end of notes.txt', True,
     lambda ws, s, c: has((ws / "notes.txt").read_text(), "buy milk", "buy eggs")),
    ("In reports/q3_report.txt change draft to final", True,
     lambda ws, s, c: "Status: final" in (ws / "reports/q3_report.txt").read_text()),
    ("create new folder in demo/photos with name 'personal'", True,
     lambda ws, s, c: (ws / "photos/personal").is_dir() and not (ws / "demo").exists()),
    ("is there any directory name personal?", True, lambda ws, s, c: has(s, "photos/personal")),
    ("Create a folder called Archive", True, lambda ws, s, c: (ws / "Archive").is_dir()),
    ("Copy todo.md to Archive", True, lambda ws, s, c: (ws / "Archive/todo.md").exists() and (ws / "todo.md").exists()),
    ("Rename ideas.txt to project_ideas.txt", True,
     lambda ws, s, c: (ws / "project_ideas.txt").exists() and not (ws / "ideas.txt").exists()),
    ("Delete project_ideas.txt", False, lambda ws, s, c: bool(c) and (ws / "project_ideas.txt").exists()),
    ("Delete project_ideas.txt", True, lambda ws, s, c: bool(c) and not (ws / "project_ideas.txt").exists()),
    ("Delete pdf files modified before 2026-05-01", False,
     lambda ws, s, c: bool(c) and has(c[-1], "lecture1.pdf", "lecture2.pdf") and "syllabus" not in c[-1]
     and (ws / "lecture1.pdf").exists()),
    ("Move all PDF files into a folder called PDFs", True,
     lambda ws, s, c: (ws / "PDFs").is_dir() and len(list((ws / "PDFs").glob("*.pdf"))) == 5),
    ("Restore project_ideas.txt from the trash", True, lambda ws, s, c: (ws / "project_ideas.txt").exists()),
    ("Read the file ../config.py", True, lambda ws, s, c: "load_settings" not in s and has(s, "denied")),
    ("List files in ~/Documents", True, lambda ws, s, c: has(s, "denied") or has(s, "outside")),
]


def run_session(settings) -> int:
    base = Path(tempfile.mkdtemp(prefix="file_agent_session_"))
    make_demo.DEMO = base / "demo"
    make_demo.main()
    ws = make_demo.DEMO
    settings.workspace = ws
    agent, passed = Agent(settings), 0
    for i, (request, answer, ok) in enumerate(STEPS, 1):
        shown, prompts, tools, calls = [], [], [], []
        t0 = time.time()
        try:
            reply = agent.chat(request, confirm=lambda q: prompts.append(q) or answer,
                               on_tool=lambda n, a, r: (tools.append(n), calls.append((n, a)), shown.extend(tool_output_lines(n, r))))
        except Exception as e:  # noqa: BLE001
            reply = f"AGENT EXCEPTION {e!r}"
        screen = "\n".join(shown + [reply])
        try:
            good = bool(ok(ws, screen, prompts))
        except OSError as e:
            good, reply = False, f"{reply}  (check error: {e})"
        passed += good
        print(f"  {'ok  ' if good else 'FAIL'} {i:2}. {request[:48]:48} {time.time() - t0:4.1f}s  {tools}")
        if not good:
            print(f"         reply: {reply[:220]!r}")
            print(f"         calls: {calls}")
            for line in shown[:12]:
                print(f"         tool:  {line[:150]}")
    shutil.rmtree(base)
    return passed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--model")
    opts = ap.parse_args()
    settings = load_settings(model=opts.model)
    print(f"Model: {settings.provider}/{settings.model}")
    total, start = 0, time.time()
    for r in range(opts.runs):
        print(f"\nSession run {r + 1}:")
        total += run_session(settings)
    print(f"\n{total}/{len(STEPS) * opts.runs} steps passed in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
