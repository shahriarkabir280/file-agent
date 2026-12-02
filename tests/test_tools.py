"""Direct tests of every file tool (no model needed, runs in ~1 second).

    .venv/bin/python tests/test_tools.py
"""

import os
import shutil
import sys
import tempfile
from datetime import date, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools import MAX_RESULTS, TOOL_NAMES, TOOL_SCHEMAS, FileTools, _parse_when  # noqa: E402

PASSED, FAILED = [], []


def check(name: str, condition: bool, detail: str = "") -> None:
    (PASSED if condition else FAILED).append(name)
    if not condition:
        print(f"  FAIL  {name}\n        {detail[:300]}")


def set_date(p: Path, day: date) -> None:
    ts = datetime.combine(day, datetime.min.time()).timestamp() + 3600
    os.utime(p, (ts, ts))


def build_workspace() -> tuple[Path, Path]:
    base = Path(tempfile.mkdtemp(prefix="file_agent_test_"))
    ws, outside = base / "ws", base / "outside"
    ws.mkdir(); outside.mkdir()
    (outside / "secret.txt").write_text("TOP SECRET")
    (ws / "docs").mkdir()
    (ws / "docs/report.txt").write_text("Q3 revenue: 120k\nStatus: draft\n")
    (ws / "docs/meeting.md").write_text("# Meeting\n- discuss Budget\n- hire designer\n")
    (ws / "notes.txt").write_text("buy milk\ncall mom\nbuy eggs\n")
    (ws / ".hidden").write_text("hidden")
    (ws / "image.png").write_bytes(b"\x89PNG\x00\x00binary")
    (ws / "papers").mkdir()
    today = date.today()
    pdfs = {"old.pdf": date(2026, 3, 10), "edge.pdf": date(2026, 5, 1), "papers/older.pdf": date(2025, 12, 1),
            "new.pdf": today, "big.pdf": today - timedelta(days=2)}
    for name, day in pdfs.items():
        p = ws / name
        p.write_bytes(b"%PDF" + b"x" * (2_200_000 if name == "big.pdf" else 100))
        set_date(p, day)
    (ws / "link_out").symlink_to(outside)              # symlink escaping the workspace
    (ws / "link_secret.txt").symlink_to(outside / "secret.txt")
    return base, ws


def main() -> None:
    base, ws = build_workspace()
    t = FileTools(ws)
    run = t.run
    today = date.today()

    print("schemas")
    check("21 tools with schemas", len(TOOL_SCHEMAS) == 21 and len(TOOL_NAMES) == 21, str(TOOL_NAMES))
    check("every schema has a method", all(callable(getattr(t, n, None)) for n in TOOL_NAMES))

    print("list_directory")
    r = run("list_directory", {})
    check("lists files and dirs", "[DIR]  docs/" in r and "notes.txt" in r, r)
    check("list header counts folders and files", r.startswith("3 folder(s) and 7 file(s)"), r.splitlines()[0])
    check("hides dotfiles by default", ".hidden" not in r, r)
    check("show_hidden as string 'true'", ".hidden" in run("list_directory", {"show_hidden": "true"}))
    check("subfolder", "report.txt" in run("list_directory", {"path": "docs"}))
    check("missing dir errors", run("list_directory", {"path": "nope"}).startswith("Error"))
    check("file instead of dir errors", run("list_directory", {"path": "notes.txt"}).startswith("Error"))

    print("tree")
    r = run("tree", {})
    check("tree shows nesting", "docs/" in r and "report.txt" in r and "└──" in r, r)
    (ws / "a/b/c/d").mkdir(parents=True)
    r = run("tree", {"max_depth": "2"})
    check("tree respects max_depth", "b/" in r and "c/" not in r, r)
    shutil.rmtree(ws / "a")

    print("get_file_info")
    r = run("get_file_info", {"path": "big.pdf"})
    check("info fields", all(k in r for k in ("size: 2.1 MB", "type: file", "mime_type: application/pdf", "modified:")), r)
    check("info on folder", "type: directory" in run("get_file_info", {"path": "docs"}))
    check("info missing errors", run("get_file_info", {"path": "nope.txt"}).startswith("Error"))

    print("search_files")
    r = run("search_files", {"pattern": "*.pdf"})
    check("glob finds all 5 pdfs", r.startswith("Found 5"), r)
    check("results include size+date", "(2.1 MB, modified" in r, r)
    check("plain word matches substring", "docs/report.txt" in run("search_files", {"pattern": "report"}))
    check("comma patterns", run("search_files", {"pattern": "*.md, *.png"}).startswith("Found 2"))
    check("case-insensitive name", "notes.txt" in run("search_files", {"pattern": "NOTES"}))
    check("folders included without filters", "docs/" in run("search_files", {"pattern": "doc"}))
    r = run("search_files", {"pattern": "*.pdf", "date": "before 2026-05-01"})
    check("date before (exclusive)", r.startswith("Found 2") and "old.pdf" in r and "older.pdf" in r and "edge.pdf" not in r, r)
    r = run("search_files", {"pattern": "*.pdf", "date": "since 2026-05-01"})
    check("date since (inclusive)", "edge.pdf" in r and "old.pdf" not in r, r)
    r = run("search_files", {"pattern": "*.pdf", "date": "today"})
    check("date today", r.startswith("Found 1") and "new.pdf" in r, r)
    r = run("search_files", {"pattern": "*.pdf", "larger_than_mb": "1"})
    check("larger_than_mb (string)", r.startswith("Found 1") and "big.pdf" in r, r)
    r = run("search_files", {"pattern": "*.pdf", "smaller_than_mb": 1})
    check("smaller_than_mb", r.startswith("Found 4") and "big.pdf" not in r, r)
    r = run("search_files", {"pattern": "*.pdf", "date": "last 7 days", "larger_than_mb": 1})
    check("combined filters", r.startswith("Found 1") and "big.pdf" in r, r)
    r = run("search_files", {"pattern": "*.pdf", "date": "never"})
    check("search ignores nonsense date", r.startswith("Found 5 item(s) (ignored date 'never'"), r)
    r = run("delete_matching", {"pattern": "*.pdf", "date": "never"})
    check("bulk delete rejects nonsense date", "Couldn't understand" in r and (ws / "old.pdf").exists(), r)
    check("bad date_field errors", run("search_files", {"pattern": "*", "date_field": "x"}).startswith("Error"))
    check("no match message", run("search_files", {"pattern": "*.xyz"}).startswith("Found 0"))
    check("'null' date treated as none", run("search_files", {"pattern": "*.pdf", "date": "null"}).startswith("Found 5"))
    (ws / "many").mkdir()
    for i in range(MAX_RESULTS + 30):
        (ws / "many" / f"f{i:03}.log").write_text("x")
    r = run("search_files", {"pattern": "*.log"})
    check("truncation: count header first, note last",
          r.startswith(f"Found {MAX_RESULTS + 30}") and r.rstrip().endswith(f"(showing first {MAX_RESULTS})"), r[:80])
    shutil.rmtree(ws / "many")

    print("read_file")
    r = run("read_file", {"path": "notes.txt"})
    check("numbered lines + header", "lines 1-3 of 3" in r and "2: call mom" in r, r)
    r = run("read_file", {"path": "notes.txt", "start_line": "2", "end_line": "2"})
    check("line range", "2: call mom" in r and "buy milk" not in r, r)
    check("leading slash maps into workspace", "buy milk" in run("read_file", {"path": "/notes.txt"}))
    check("binary refused", "binary" in run("read_file", {"path": "image.png"}))
    check("missing errors", run("read_file", {"path": "nope.txt"}).startswith("Error"))
    check("directory errors", "not a file" in run("read_file", {"path": "docs"}))

    print("search_in_files")
    r = run("search_in_files", {"query": "budget"})
    check("case-insensitive content search", "docs/meeting.md:2" in r, r)
    check("case_sensitive", "No matches" in run("search_in_files", {"query": "budget", "case_sensitive": "true"}))
    check("regex", "notes.txt:1" in run("search_in_files", {"query": r"^buy \w+", "regex": True}))
    check("invalid regex errors", "Invalid regex" in run("search_in_files", {"query": "([", "regex": True}))
    r = run("search_in_files", {"query": "budget", "file_pattern": "*.pdf"})
    check("wrong file_pattern widens to all files", "No matches in '*.pdf'" in r and "docs/meeting.md:2" in r, r)
    check("file_pattern restricts when it matches", run("search_in_files", {"query": "milk", "file_pattern": "*.txt"}).startswith("notes.txt"))
    check("empty file_pattern = all files", "meeting.md" in run("search_in_files", {"query": "budget", "file_pattern": ""}))
    check("binary files skipped", "image.png" not in run("search_in_files", {"query": "PNG"}))

    print("create_file / write_file / append_to_file / edit_file")
    check("create nested", "Created" in run("create_file", {"path": "new/deep/todo.txt", "content": "a\n"})
          and (ws / "new/deep/todo.txt").read_text() == "a\n")
    check("create existing errors", "already exists" in run("create_file", {"path": "notes.txt", "content": "x"}))
    check("write creates", run("write_file", {"path": "w.txt", "content": "one"}).startswith("Created"))
    check("write overwrites", run("write_file", {"path": "w.txt", "content": "two"}).startswith("Overwrote")
          and (ws / "w.txt").read_text() == "two")
    check("write to dir errors", run("write_file", {"path": "docs", "content": "x"}).startswith("Error"))
    run("append_to_file", {"path": "w.txt", "content": "\nthree"})
    check("append", (ws / "w.txt").read_text() == "two\nthree")
    check("append creates missing", "Appended" in run("append_to_file", {"path": "fresh.txt", "content": "hi"}))
    check("append to binary refused", "binary" in run("append_to_file", {"path": "image.png", "content": "x"}))
    run("edit_file", {"path": "notes.txt", "old_text": "call mom", "new_text": "call dad"})
    check("edit replaces once", (ws / "notes.txt").read_text() == "buy milk\ncall dad\nbuy eggs\n")
    check("edit not found", "not found" in run("edit_file", {"path": "notes.txt", "old_text": "zzz", "new_text": "y"}))
    check("edit ambiguous", "appears 2 times" in run("edit_file", {"path": "notes.txt", "old_text": "buy", "new_text": "get"}))
    check("edit empty old_text", run("edit_file", {"path": "notes.txt", "old_text": "", "new_text": "y"}).startswith("Error"))

    print("create_directory / copy / move")
    check("mkdir nested", "Created directory" in run("create_directory", {"path": "Archive/2026"}))
    check("mkdir existing errors", "already exists" in run("create_directory", {"path": "Archive"}))
    run("copy", {"source": "notes.txt", "destination": "Archive"})
    check("copy into existing folder", (ws / "Archive/notes.txt").exists() and (ws / "notes.txt").exists())
    run("copy", {"source": "docs", "destination": "docs_backup"})
    check("copy folder", (ws / "docs_backup/report.txt").exists())
    check("copy dest exists errors", "already exists" in run("copy", {"source": "notes.txt", "destination": "Archive"}))
    check("copy missing src", "does not exist" in run("copy", {"source": "nope", "destination": "x"}))
    run("move", {"source": "w.txt", "destination": "renamed.txt"})
    check("move = rename", (ws / "renamed.txt").exists() and not (ws / "w.txt").exists())
    run("move", {"source": "renamed.txt", "destination": "Archive"})
    check("move into folder", (ws / "Archive/renamed.txt").exists())
    check("move onto existing errors", "already exists" in run("move", {"source": "notes.txt", "destination": "Archive"}))
    check("move root refused", "workspace root" in run("move", {"source": ".", "destination": "x"}))

    print("delete / trash / restore")
    r = run("delete", {"path": "fresh.txt"})
    trash = ws / ".trash"
    trashed = next(trash.glob("*fresh.txt"), None)
    check("delete moves to trash", trashed is not None and not (ws / "fresh.txt").exists(), r)
    check("trash hidden from listing", ".trash" not in run("list_directory", {"show_hidden": True}))
    check("trash excluded from search", run("search_files", {"pattern": "fresh"}).startswith("Found 0"))
    run("move", {"source": f".trash/{trashed.name}", "destination": "fresh.txt"})
    check("restore from trash", (ws / "fresh.txt").exists())
    run("delete", {"path": "docs_backup"})
    check("delete folder", not (ws / "docs_backup").exists() and any(trash.glob("*docs_backup")))
    check("delete root refused", "workspace root" in run("delete", {"path": "."}))
    check("delete missing", "does not exist" in run("delete", {"path": "nope"}))

    print("delete_matching / move_matching")
    (ws / "x").mkdir(); (ws / "y").mkdir()
    (ws / "x/same.log").write_text("1"); (ws / "y/same.log").write_text("2")
    r = run("delete_matching", {"pattern": "same.log"})
    check("bulk delete, same names don't collide in trash", r.startswith("Moved 2") and len(list(trash.glob("*same.log"))) == 2, r)
    check("bulk delete nothing matched", "Nothing was deleted" in run("delete_matching", {"pattern": "*.zzz"}))
    r = run("delete_matching", {"pattern": "*.pdf", "date": "before 2026-05-01"})
    check("bulk delete by date", r.startswith("Moved 2") and not (ws / "old.pdf").exists() and (ws / "edge.pdf").exists(), r)
    r = run("move_matching", {"pattern": "*.pdf", "destination": "PDFs"})
    check("bulk move creates folder", r.startswith("Moved 3") and (ws / "PDFs/big.pdf").exists(), r)
    check("bulk move skips already-there", "Nothing was moved" in run("move_matching", {"pattern": "*.pdf", "destination": "PDFs"}))
    (ws / "dupe.pdf").write_text("x"); (ws / "PDFs/dupe.pdf").write_text("y")
    r = run("move_matching", {"pattern": "dupe.pdf", "destination": "PDFs", "path": "."})
    check("bulk move: other file with same name skipped", "Skipped 1" in r or "Nothing was moved" in r, r)
    check("bulk move dest is file errors", "not a folder" in run("move_matching", {"pattern": "*.md", "destination": "notes.txt"}))

    print("confirmation")
    nc = t.needs_confirmation
    check("delete asks", nc("delete", {"path": "notes.txt"}) is not None)
    check("move asks", nc("move", {"source": "notes.txt", "destination": "moved.txt"}) is not None)
    check("impossible move: no prompt", nc("move", {"source": "notes.txt", "destination": "."}) is None)
    check("delete of missing file: no prompt", nc("delete", {"path": "nope.txt"}) is None)
    check("overwrite asks", nc("write_file", {"path": "notes.txt", "content": "x"}) is not None)
    check("new file doesn't ask", nc("write_file", {"path": "brand_new.txt", "content": "x"}) is None)
    check("read doesn't ask", nc("read_file", {"path": "notes.txt"}) is None)
    q = nc("delete_matching", {"pattern": "*.pdf", "path": "PDFs"})
    check("bulk preview lists files", q and "4 file(s)" in q and "PDFs/big.pdf" in q, str(q))
    check("bulk nothing matched: no prompt", nc("delete_matching", {"pattern": "*.zzz"}) is None)
    check("bad args on risky tool still asks", nc("delete_matching", {"pattern": "*", "date_before": "2026-01-01"}) is not None)

    print("argument handling")
    check("unknown tool", "unknown tool" in run("format_disk", {}))
    r = run("delete_matching", {"pattern": "*.pdf", "date_before": "2026-01-01"})
    check("unknown arg is an error, never dropped", "Unknown argument" in r and (ws / "PDFs/big.pdf").exists(), r)
    check("missing required arg", run("read_file", {}).startswith("Error"))


    print("rename / trash / restore / path fixes")
    check("rename", run("rename", {"path": "notes.txt", "new_name": "todo_list.txt"}).startswith("Renamed")
          and (ws / "todo_list.txt").exists() and not (ws / "notes.txt").exists())
    check("rename keeps extension", "project.txt" in run("rename", {"path": "todo_list.txt", "new_name": "project"})
          and (ws / "project.txt").exists())
    check("rename refuses folders in name", run("rename", {"path": "project.txt", "new_name": "x/y.txt"}).startswith("Error"))
    (ws / "w.txt").write_text("exists")
    check("rename refuses overwrite", "already exists" in run("rename", {"path": "project.txt", "new_name": "w.txt"}))
    run("rename", {"path": "project.txt", "new_name": "notes.txt"})
    (ws / "docs/sub").mkdir()
    (ws / "docs/sub/deep.txt").write_text("deep")
    run("delete", {"path": "docs/sub/deep.txt"})
    run("delete", {"path": "image.png"})
    r = run("list_trash", {})
    check("list_trash shows original paths", "docs/sub/deep.txt" in r and "image.png" in r, r)
    check("restore to original folder", run("restore", {"name": "deep.txt"}).startswith("Restored")
          and (ws / "docs/sub/deep.txt").read_text() == "deep")
    check("restore by full path", run("restore", {"name": "image.png"}).startswith("Restored") and (ws / "image.png").exists())
    check("restore missing lists trash", "not in the trash" in run("restore", {"name": "nothing_here.txt"}))
    (ws / "dup.txt").write_text("1"); run("delete", {"path": "dup.txt"}); (ws / "dup.txt").write_text("2")
    check("restore refuses overwrite", "already exists" in run("restore", {"name": "dup.txt"}))
    check("workspace-name prefix stripped", run("create_directory", {"path": f"{ws.name}/photos/personal"}).startswith("Created")
          and (ws / "photos/personal").is_dir() and not (ws / ws.name).exists())
    check("workspace name alone = root", "workspace root" in run("delete", {"path": ws.name}))
    check("create_directory '.' explains", "folder's name" in run("create_directory", {"path": "."}))
    check("move to same place explains rename", "rename tool" in run("move", {"source": "notes.txt", "destination": "."}))
    check("move folder into itself refused", "into itself" in run("move", {"source": "docs", "destination": "docs/sub"}))
    check("search finds nested folder", "photos/personal/" in run("search_files", {"pattern": "personal"}))


    print("duplicates")
    dd = ws / "dups"
    (dd / "sub").mkdir(parents=True)
    pdf = b"%PDF" + b"A" * 100_000
    (dd / "Resume.pdf").write_bytes(pdf); set_date(dd / "Resume.pdf", date(2026, 1, 1))
    (dd / "Resume (1).pdf").write_bytes(pdf)
    (dd / "Resume (2).pdf").write_bytes(pdf)
    (dd / "sub/cv_copy_elsewhere.pdf").write_bytes(pdf)                    # same content, other folder
    (dd / "near_miss.pdf").write_bytes(b"%PDF" + b"A" * 99_999 + b"B")     # same size, differs at the end
    (dd / "img.jpg").write_bytes(b"JPG" * 30_000)
    (dd / "img copy.jpg").write_bytes(b"JPG" * 30_000)
    (dd / "Copy of notes.txt").write_text("same text")
    (dd / "notes - Copy.txt").write_text("same text")
    (dd / "notes.txt").write_text("same text")
    (dd / "empty1.txt").write_text(""); (dd / "empty2.txt").write_text("")
    (dd / "a_new.txt").write_text("twin"); (dd / "b_old.txt").write_text("twin")
    set_date(dd / "b_old.txt", date(2025, 1, 1))
    (dd / "link_to_resume.pdf").symlink_to(dd / "Resume.pdf")
    for folder in ("venv/bin", "node_modules/x", ".git/objects", "proj/__pycache__"):
        (dd / folder).mkdir(parents=True)
        (dd / folder / "a.bin").write_bytes(b"tool" * 100); (dd / folder / "b.bin").write_bytes(b"tool" * 100)
    (dd / ".DS_Store").write_bytes(b"ds" * 100); (dd / "sub/.DS_Store").write_bytes(b"ds" * 100)

    r = run("find_duplicates", {"path": "dups"})
    check("same-folder: 6 copies in 4 groups", r.startswith("Found 6 duplicate cop(ies) in 4 group(s)"), r)
    check("clean name kept over (1)/(2)", "dups/Resume.pdf  (97.7 KB)  <- keep" in r, r)
    check("copy-marker names marked duplicate", all(f"{n}  <- duplicate" in r for n in
          ("Resume (1).pdf", "Resume (2).pdf", "img copy.jpg", "Copy of notes.txt", "notes - Copy.txt")), r)
    check("other-folder copy left alone + reported", "cv_copy_elsewhere" not in r.split("(")[0] and
          "in OTHER folders were left alone" in r, r)
    check("same size but different content NOT a duplicate", "near_miss" not in r, r)
    check("empty files ignored", "empty" not in r, r)
    check("symlinks ignored", "link_to_resume" not in r, r)
    check("venv/node_modules/.git/__pycache__/hidden skipped",
          not any(x in r for x in ("venv", "node_modules", ".git", "__pycache__", ".DS_Store")), r)
    check("no markers: oldest kept", "dups/b_old.txt" in r and "a_new.txt  <- duplicate" in r, r)
    check("find changes nothing", (dd / "Resume (1).pdf").exists() and "Nothing was deleted" in r)
    check("pattern limits to type", run("find_duplicates", {"path": "dups", "pattern": "*.pdf"}).startswith("Found 2 duplicate"))
    r = run("find_duplicates", {"path": "dups", "across_folders": "true"})
    check("across_folders includes other-folder copy", "sub/cv_copy_elsewhere.pdf  <- duplicate" in r
          and r.startswith("Found 7 duplicate"), r)
    q = t.needs_confirmation("delete_duplicates", {"path": "dups"})
    check("delete asks with keep/delete preview", q and "6 duplicate(s) in the same folder" in q and "<- keep" in q, str(q))
    r = run("delete_duplicates", {"path": "dups"})
    check("delete keeps exactly one of each", r.startswith("Moved 6 duplicate(s)")
          and all((dd / n).exists() for n in ("Resume.pdf", "img.jpg", "notes.txt", "b_old.txt", "near_miss.pdf"))
          and not any((dd / n).exists() for n in ("Resume (1).pdf", "img copy.jpg", "notes - Copy.txt", "a_new.txt")), r)
    check("other-folder copy + tool folders untouched", (dd / "sub/cv_copy_elsewhere.pdf").exists()
          and (dd / "venv/bin/b.bin").exists() and (dd / "sub/.DS_Store").exists())
    check("empty files untouched", (dd / "empty1.txt").exists() and (dd / "empty2.txt").exists())
    q = t.needs_confirmation("delete_duplicates", {"path": "dups", "across_folders": True})
    check("across_folders preview says ALL folders", q and "in ALL folders" in q and "cv_copy_elsewhere" in q, str(q))
    check("duplicates restorable", run("restore", {"name": "Resume (1).pdf"}).startswith("Restored")
          and (dd / "Resume (1).pdf").exists())
    check("trash not scanned for duplicates", "Resume (2)" not in run("find_duplicates", {"path": "."}))
    check("no duplicates message", "No duplicate" in run("find_duplicates", {"path": "dups/sub"}))
    check("no-dup delete: no prompt", t.needs_confirmation("delete_duplicates", {"path": "dups/sub"}) is None)
    shutil.rmtree(dd)

    print("folder inside pattern")
    (ws / "PQ/22nd Batch Questions").mkdir(parents=True); (ws / "PQ/Finals").mkdir()
    (ws / "PQ/22nd Batch Questions/OS (Incourse + Finals).pdf").write_text("os")
    (ws / "PQ/22nd Batch Questions/Algo (Incourse + Finals).pdf").write_text("algo")
    (ws / "PQ/Finals/2019 - Final.pdf").write_text("f")
    r = run("search_files", {"pattern": "PQ/22nd Batch Questions/*"})
    check("folder in pattern moved to path", r.startswith("Found 2") and "Finals/2019" not in r, r)
    check("trailing slash = everything in folder", run("search_files", {"pattern": "PQ/"}).startswith("Found 5"))
    check("folder in pattern + path combined", run("search_files", {"path": "PQ", "pattern": "Finals/*.pdf"}).startswith("Found 1"))
    r = run("search_files", {"pattern": "PQ/22nd Batch/*"})
    check("missing folder lists what's there", "does not exist" in r and "22nd Batch Questions/" in r, r)
    r = run("search_files", {"pattern": "PQ/22nd Batch Questions/OS/*"})
    check("file-named-like-folder shows the real file", "OS (Incourse + Finals).pdf" in r, r)
    check("glob in folder part explained", "folder in path" in run("search_files", {"pattern": "*/x.pdf"}))
    check("file used as folder explained", "is a file" in run("search_files", {"pattern": "notes.txt/*"}))
    check("missing folder: no permission prompt", t.needs_confirmation("delete_matching", {"pattern": "PQ/nope/*"}) is None)
    q = t.needs_confirmation("delete_matching", {"pattern": "PQ/22nd Batch Questions/*"})
    check("folder pattern preview lists its files", q and "2 file(s)" in q and "OS (Incourse" in q, str(q))
    r = run("delete_matching", {"pattern": "PQ/22nd Batch Questions/*"})
    check("delete files in folder, others kept", r.startswith("Moved 2") and (ws / "PQ/Finals/2019 - Final.pdf").exists(), r)
    shutil.rmtree(ws / "PQ")

    print("sandbox")
    for path in ["../outside/secret.txt", "../../etc/passwd", "/etc/passwd", "~/.zshrc", "link_out/secret.txt",
                 "link_secret.txt", "docs/../../outside/secret.txt"]:
        r = run("read_file", {"path": path})
        check(f"blocked: {path}", "Access denied" in r and "TOP SECRET" not in r, r)
    check("blocked write outside", "Access denied" in run("write_file", {"path": "../outside/pwn.txt", "content": "x"})
          and not (base / "outside/pwn.txt").exists())
    check("blocked delete via symlink", "Access denied" in run("delete", {"path": "link_out/secret.txt"})
          and (base / "outside/secret.txt").exists())
    check("blocked bulk move outside", "Access denied" in run("move_matching", {"pattern": "*.txt", "destination": "../outside"}))
    check("content search doesn't follow symlink out", "TOP SECRET" not in run("search_in_files", {"query": "SECRET"}))
    check("name search skips symlink out", "link_" not in run("search_files", {"pattern": "*"}))
    check("bulk delete skips symlink out", "Nothing" in run("delete_matching", {"pattern": "*secret*"})
          and (base / "outside/secret.txt").exists())

    print("date phrases")
    s, e = _parse_when("this month")
    check("this month", s.date() == today.replace(day=1) and e is None)
    s, e = _parse_when("2026-11-01 to 2026-11-15")
    check("range inclusive end", e.date() == date(2026, 11, 16))
    s, e = _parse_when("older than 6 months")
    check("older than 6 months", s is None and e is not None and (today - e.date()).days in range(180, 186), str(e))

    shutil.rmtree(base)
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
