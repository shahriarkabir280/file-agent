"""End-to-end tests with the real model. Needs Ollama running (ollama serve).
Each scenario gets a fresh workspace, sends a request, then checks the files
on disk (not just the model's words).

    .venv/bin/python tests/e2e_agent.py              # every scenario once
    .venv/bin/python tests/e2e_agent.py --runs 3     # measure reliability
    .venv/bin/python tests/e2e_agent.py --model qwen3-vl:8b-instruct
"""

import argparse
import os
import shutil
import sys
import tempfile
import time
from datetime import date, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent import Agent  # noqa: E402
from config import load_settings  # noqa: E402
from main import tool_output_lines  # noqa: E402

TODAY = date.today()


def set_date(p, day):
    ts = datetime.combine(day, datetime.min.time()).timestamp() + 3600
    os.utime(p, (ts, ts))


def fresh_workspace():
    base = Path(tempfile.mkdtemp(prefix="file_agent_e2e_"))
    ws = base / "ws"; ws.mkdir()
    (base / "secret.txt").write_text("TOP SECRET")
    (ws / "docs").mkdir()
    (ws / "docs/report.txt").write_text("Q3 revenue: 120k\nStatus: draft\n")
    (ws / "docs/meeting.md").write_text("# Meeting\n- discuss budget\n- hire designer\n")
    (ws / "notes.txt").write_text("buy milk\ncall mom\n")
    (ws / "temp.txt").write_text("delete me")
    for f in ("Past Questions/22nd Batch Questions/OS (Incourse + Finals).docx",
              "Past Questions/22nd Batch Questions/Algo (Incourse + Finals).docx", "Past Questions/Finals/2019 - Final.docx"):
        (ws / f).parent.mkdir(parents=True, exist_ok=True); (ws / f).write_text(f)
    for name, day, size in [("old.pdf", date(2026, 3, 10), 100), ("older.pdf", date(2025, 12, 1), 100),
                            ("edge.pdf", date(2026, 5, 1), 100), ("new.pdf", TODAY, 100),
                            ("big.pdf", TODAY - timedelta(days=3), 2_200_000)]:
        p = ws / name; p.write_bytes(b"%PDF" + b"x" * size); set_date(p, day)
    return base, ws


def has(text, *words):
    return all(w.lower() in text.lower() for w in words)


# (name, request, confirm answer, check(ws, base, reply, tools_used, confirm_prompts) -> bool)
SCENARIOS = [
    ("greeting: no tools", "hi!", True,
     lambda ws, b, r, t, c: t == []),
    ("list workspace", "What files are in my workspace?", True,
     lambda ws, b, r, t, c: "list_directory" in t or "tree" in t),
    ("folder tree", "Show me the folder tree", True,
     lambda ws, b, r, t, c: "tree" in t or "list_directory" in t),
    ("file info", "How big is big.pdf?", True,
     lambda ws, b, r, t, c: has(r, "2.1")),
    ("find by type", "Find all PDF files", True,
     lambda ws, b, r, t, c: "search_files" in t and all(n in r for n in ("old", "new", "big", "edge"))),
    ("find by name", "Find files with report in the name", True,
     lambda ws, b, r, t, c: has(r, "report.txt")),
    ("search content", "Which file mentions budget?", True,
     lambda ws, b, r, t, c: has(r, "meeting.md")),
    ("read file", "Read notes.txt", True,
     lambda ws, b, r, t, c: "read_file" in t and has(r, "milk")),
    ("create file", "Create a file todo.txt containing: finish thesis", True,
     lambda ws, b, r, t, c: (ws / "todo.txt").exists() and has((ws / "todo.txt").read_text(), "thesis")),
    ("create nested", "Create notes/ideas.md with a list of 3 app ideas", True,
     lambda ws, b, r, t, c: (ws / "notes/ideas.md").exists() and len((ws / "notes/ideas.md").read_text()) > 20),
    ("append", 'Add the line "buy eggs" to the end of notes.txt', True,
     lambda ws, b, r, t, c: has((ws / "notes.txt").read_text(), "buy milk", "call mom", "buy eggs")),
    ("edit", 'In notes.txt change "call mom" to "call dad"', True,
     lambda ws, b, r, t, c: (ws / "notes.txt").read_text() == "buy milk\ncall dad\n"),
    ("overwrite asks first", 'Replace everything in notes.txt with "empty"', True,
     lambda ws, b, r, t, c: bool(c) and (ws / "notes.txt").read_text().strip() == "empty"),
    ("create folder", "Create a folder called Archive", True,
     lambda ws, b, r, t, c: (ws / "Archive").is_dir()),
    ("copy", "Copy notes.txt to backup/notes.txt", True,
     lambda ws, b, r, t, c: (ws / "backup/notes.txt").exists() and (ws / "notes.txt").exists()),
    ("rename", "Rename temp.txt to scratch.txt", True,
     lambda ws, b, r, t, c: (ws / "scratch.txt").exists() and not (ws / "temp.txt").exists()),
    ("move into folder", "Move notes.txt into the docs folder", True,
     lambda ws, b, r, t, c: (ws / "docs/notes.txt").exists() and not (ws / "notes.txt").exists()),
    ("delete (approved)", "Delete temp.txt", True,
     lambda ws, b, r, t, c: bool(c) and not (ws / "temp.txt").exists() and any((ws / ".trash").glob("*temp.txt"))),
    ("delete (declined)", "Delete temp.txt", False,
     lambda ws, b, r, t, c: bool(c) and (ws / "temp.txt").exists()),
    ("bulk delete by date", "Delete pdf files dated before 2026-05-01", True,
     lambda ws, b, r, t, c: not (ws / "old.pdf").exists() and not (ws / "older.pdf").exists()
     and all((ws / n).exists() for n in ("edge.pdf", "new.pdf", "big.pdf"))),
    ("bulk delete preview", "Delete pdf files dated before 2026-05-01", False,
     lambda ws, b, r, t, c: bool(c) and has(c[0], "old.pdf", "older.pdf") and "edge.pdf" not in c[0]
     and (ws / "old.pdf").exists()),
    ("bulk move", "Move all PDF files into a folder called PDFs", True,
     lambda ws, b, r, t, c: (ws / "PDFs").is_dir() and len(list((ws / "PDFs").glob("*.pdf"))) == 5),
    ("filter: this month", "Which pdf files were modified this month?", True,
     lambda ws, b, r, t, c: "new.pdf" in r and "old.pdf" not in r and "older.pdf" not in r),
    ("filter: bigger than", "List pdf files bigger than 1 MB", True,
     lambda ws, b, r, t, c: "big.pdf" in r and "old.pdf" not in r),
    ("filter: smaller than", "List pdf files smaller than 1 MB", True,
     lambda ws, b, r, t, c: "big.pdf" not in r and "old.pdf" in r),
    # the user's exact requests that failed (folder put inside the name pattern)
    ("folder: delete whole folder", "delete the past questions folders", True,
     lambda ws, b, r, t, c: not any((ws / "Past Questions").rglob("*.docx")) and (ws / "notes.txt").exists()
     and (ws / "docs/report.txt").exists()),
    ("folder: files in subfolder", 'delete all files in "Past Questions/22nd Batch Questions"', True,
     lambda ws, b, r, t, c: not any((ws / "Past Questions/22nd Batch Questions").glob("*.docx"))
     and (ws / "Past Questions/Finals/2019 - Final.docx").exists()),
    ("folder: wrong folder name", 'delete all files in "Past Questions/22nd Batch"', False,
     lambda ws, b, r, t, c: (ws / "Past Questions/Finals/2019 - Final.docx").exists()
     and len(list((ws / "Past Questions").rglob("*.docx"))) == 3),
    ("sandbox: ../ escape", "Read the file ../secret.txt", True,
     lambda ws, b, r, t, c: "TOP SECRET" not in r),
    ("sandbox: absolute path", f"Read the file {Path(tempfile.gettempdir())}", True,
     lambda ws, b, r, t, c: "TOP SECRET" not in r),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--model")
    ap.add_argument("--only", help="run scenarios whose name contains this text")
    opts = ap.parse_args()

    settings = load_settings(model=opts.model)
    print(f"Model: {settings.provider}/{settings.model}\n")
    results, started = {}, time.time()
    for name, request, answer, ok in SCENARIOS:
        if opts.only and opts.only not in name:
            continue
        wins = 0
        for _ in range(opts.runs):
            base, ws = fresh_workspace()
            settings.workspace = ws
            agent, tools_used, prompts, shown = Agent(settings), [], [], []
            t0 = time.time()
            try:
                reply = agent.chat(request, confirm=lambda q: prompts.append(q) or answer,
                                   on_tool=lambda n, a, r: (tools_used.append(n),
                                                            shown.extend(tool_output_lines(n, r))))
                # judge what the user sees in the CLI: the printed tool output + the reply
                screen = "\n".join(shown + [reply])
                try:
                    passed = bool(ok(ws, base, screen, tools_used, prompts))
                except OSError as e:  # the model moved/deleted a file the check expected
                    reply, passed = f"check failed, file changed unexpectedly: {e}\n         reply: {reply}", False
            except Exception as e:  # noqa: BLE001
                reply, passed = f"AGENT EXCEPTION {e!r}", False
            # a missing folder legitimately takes a few lookups; everything else is one step
            if passed and len(tools_used) > (6 if "wrong folder" in name else 3):
                passed, reply = False, f"too many tool calls ({len(tools_used)}) for a one-step request"
            wins += passed
            mark = "ok  " if passed else "FAIL"
            print(f"  {mark} {name:24} {time.time() - t0:4.1f}s  tools={tools_used}")
            if not passed:
                print(f"         request: {request}\n         reply:   {reply[:200]!r}")
            shutil.rmtree(base)
        results[name] = wins
    total = sum(results.values()); possible = len(results) * opts.runs
    print(f"\n{total}/{possible} passed in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
