"""File tools the agent can call.

Every path is resolved against a single workspace root, and anything that
would escape it (e.g. "../../etc/passwd") is rejected. Deletes go to a
.trash folder inside the workspace instead of being permanent.
"""

import calendar
import fnmatch
import hashlib
import inspect
import json
import mimetypes
import re
import shutil
from datetime import date, datetime, timedelta
from pathlib import Path

MAX_READ_CHARS = 50_000      # cap on text returned by read_file
MAX_RESULTS = 200            # cap on list/search results
MAX_SEARCH_FILE_BYTES = 5_000_000  # skip huge files in content search
TRASH_DIR = ".trash"
TRASH_INDEX = "index.json"
# never scanned for duplicates: identical files there are intentional
DUPLICATE_SKIP_DIRS = {"venv", "env", "node_modules", "site-packages", "dist-packages", "__pycache__",
                       "Library", "Applications", "build", "dist", "target", "vendor"}


class ToolError(Exception):
    """An expected failure that should be reported back to the model."""


def _human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


DATE_EXAMPLES = ("'before 2026-05-01', 'after 2026-05-01', 'since 2026-05-01', 'on 2026-11-27', "
                 "'2026-11-01 to 2026-11-15', '2026-11' (whole month), 'today', 'yesterday', 'this week', "
                 "'last week', 'this month', 'last month', 'this year', 'last 7 days', 'older than 30 days'")


def _parse_when(text: str | None) -> tuple[datetime | None, datetime | None]:
    """Turn a date phrase into (start, end) where start is inclusive and end is
    exclusive. Done in code so the model never does date arithmetic."""
    if text is None or not str(text).strip():
        return None, None
    s = " ".join(str(text).strip().lower().split())
    today = datetime.combine(date.today(), datetime.min.time())
    day = timedelta(days=1)
    D = r"(\d{4}-\d{2}-\d{2})"

    def d(x: str) -> datetime:
        try:
            return datetime.strptime(x, "%Y-%m-%d")
        except ValueError:
            raise ToolError(f"'{x}' is not a valid date.")

    def month_start(y: int, m: int) -> datetime:
        return datetime(y + (m - 1) // 12, (m - 1) % 12 + 1, 1)

    def ago(n: int, unit: str) -> datetime:
        unit = unit.rstrip("s")
        if unit == "month":
            first = month_start(today.year, today.month - n)
            return first.replace(day=min(today.day, calendar.monthrange(first.year, first.month)[1]))
        if unit == "year":
            return today.replace(year=today.year - n)
        return today - timedelta(days=n * (7 if unit == "week" else 1))

    if m := re.fullmatch(rf"(?:before|older than|earlier than|until|till) {D}", s):
        return None, d(m[1])
    if m := re.fullmatch(rf"(?:after|later than|newer than) {D}", s):
        return d(m[1]) + day, None
    if m := re.fullmatch(rf"(?:since|from|on or after) {D}", s):
        return d(m[1]), None
    if m := re.fullmatch(rf"(?:on )?{D}", s):
        return d(m[1]), d(m[1]) + day
    if m := re.fullmatch(rf"(?:between |from )?{D} (?:to|and|until|-) {D}", s):
        return d(m[1]), d(m[2]) + day
    if m := re.fullmatch(r"(?:in )?(\d{4})-(\d{2})", s):
        return month_start(int(m[1]), int(m[2])), month_start(int(m[1]), int(m[2]) + 1)
    if m := re.fullmatch(r"(?:in )?(\d{4})", s):
        return datetime(int(m[1]), 1, 1), datetime(int(m[1]) + 1, 1, 1)
    if m := re.fullmatch(r"(?:last|past|in the last|within) (\d+) (days?|weeks?|months?|years?)", s):
        return ago(int(m[1]), m[2]), None
    if m := re.fullmatch(r"older than (\d+) (days?|weeks?|months?|years?)", s):
        return None, ago(int(m[1]), m[2])
    monday = today - timedelta(days=today.weekday())
    named = {
        "today": (today, today + day),
        "yesterday": (today - day, today),
        "this week": (monday, None),
        "last week": (monday - 7 * day, monday),
        "this month": (today.replace(day=1), None),
        "last month": (month_start(today.year, today.month - 1), today.replace(day=1)),
        "this year": (datetime(today.year, 1, 1), None),
        "last year": (datetime(today.year - 1, 1, 1), datetime(today.year, 1, 1)),
    }
    if s in named:
        return named[s]
    raise ToolError(f"Couldn't understand the date '{text}'. Use a form like: {DATE_EXAMPLES}.")


def _timestamp(st, date_field: str) -> float:
    if date_field == "created":
        return getattr(st, "st_birthtime", st.st_ctime)  # birthtime exists on macOS
    return st.st_mtime


def _summarize(header: str, items: list[str], limit: int = 100) -> str:
    lines = [header] + [f"  {i}" for i in items[:limit]]
    if len(items) > limit:
        lines.append(f"  ... and {len(items) - limit} more")
    return "\n".join(lines)


def _is_binary(path: Path) -> bool:
    with path.open("rb") as f:
        return b"\x00" in f.read(8192)


class FileTools:
    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    # ---------- path safety ----------

    def _resolve(self, path: str | None) -> Path:
        path = (path or ".").strip()
        candidate = Path(path).expanduser()
        if candidate.is_absolute():
            resolved = candidate.resolve()
            # Models often write "/notes.txt" meaning "notes.txt in the workspace".
            # Remap a leading "/" to the workspace root, unless the path is "~/..."
            # or names a real location outside the workspace.
            if not self._inside(resolved) and not path.startswith("~") and not resolved.exists():
                resolved = (self.root / path.lstrip("/")).resolve()
        else:
            # "demo/photos" while the workspace IS demo: the user means "photos".
            parts = candidate.parts
            if parts and parts[0] == self.root.name and not (self.root / parts[0]).exists():
                candidate = Path(*parts[1:]) if len(parts) > 1 else Path(".")
            resolved = (self.root / candidate).resolve()
        if not self._inside(resolved):
            raise ToolError(
                f"Access denied: '{path}' is outside the workspace ({self.root}). "
                "Tell the user they can switch folders with the /workspace command."
            )
        return resolved

    def _inside(self, p: Path) -> bool:
        return p == self.root or self.root in p.parents

    def _rel(self, p: Path) -> str:
        rel = p.relative_to(self.root).as_posix()
        return rel if rel != "." else "."

    def _is_trash(self, p: Path) -> bool:
        return TRASH_DIR in p.relative_to(self.root).parts

    def _walk(self, folder: Path, pattern: str = "*"):
        """Recursive scan that skips the trash and any symlink leading outside
        the workspace (otherwise search/bulk tools could read or move files
        that the path check would block)."""
        for p in folder.rglob(pattern):
            if self._is_trash(p):
                continue
            try:
                if not self._inside(p.resolve()):
                    continue
            except OSError:
                continue
            yield p

    def _not_a_folder(self, path: str, p: Path) -> str:
        """Explain a bad folder path and show what IS there, so the model can
        pick the right name (e.g. 'OS' is really the file 'OS (Finals).pdf')."""
        if p.is_file():
            return f"'{path}' is a file, not a folder. To delete it, use delete with path='{self._rel(p)}'."
        parent = p.parent
        while not parent.is_dir() and parent != self.root:
            parent = parent.parent
        names = sorted(e.name + ("/" if e.is_dir() else "") for e in parent.iterdir()
                       if not e.name.startswith("."))[:25]
        return (f"Folder '{path}' does not exist. '{self._rel(parent)}' contains: "
                f"{', '.join(names) or 'nothing'}.")

    def _require_file(self, p: Path, path: str) -> None:
        if not p.exists():
            raise ToolError(f"'{path}' does not exist.")
        if not p.is_file():
            raise ToolError(f"'{path}' is not a file.")

    def _require_text(self, p: Path, path: str) -> None:
        self._require_file(p, path)
        if _is_binary(p):
            raise ToolError(f"'{path}' is a binary file and can't be read as text.")

    # ---------- 1. navigation & discovery ----------

    def list_directory(self, path: str = ".", show_hidden: bool = False) -> str:
        d = self._resolve(path)
        if not d.is_dir():
            raise ToolError(f"'{path}' is not a directory.")
        entries = [e for e in sorted(d.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower()))
                   if e.name != TRASH_DIR and (show_hidden or not e.name.startswith("."))]
        if not entries:
            return f"'{path}' is empty."
        n_dirs = sum(e.is_dir() for e in entries)
        # Give the counts up front: small models miscount long lists.
        lines = [f"{n_dirs} folder(s) and {len(entries) - n_dirs} file(s) in {self._rel(d)}:"]
        for e in entries:
            st = e.stat()
            modified = datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M")
            if e.is_dir():
                lines.append(f"[DIR]  {e.name}/  (modified {modified})")
            else:
                lines.append(f"[FILE] {e.name}  {_human_size(st.st_size)}  (modified {modified})")
            if len(lines) > MAX_RESULTS:
                lines.append(f"... truncated at {MAX_RESULTS} entries")
                break
        return "\n".join(lines)

    def tree(self, path: str = ".", max_depth: int = 3) -> str:
        d = self._resolve(path)
        if not d.is_dir():
            raise ToolError(f"'{path}' is not a directory.")
        lines = [self._rel(d) + "/"]
        count = 0

        def walk(folder: Path, prefix: str, depth: int) -> None:
            nonlocal count
            if depth > max_depth or count >= MAX_RESULTS:
                return
            entries = [e for e in sorted(folder.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower()))
                       if not e.name.startswith(".")]
            for i, e in enumerate(entries):
                count += 1
                if count > MAX_RESULTS:
                    lines.append(prefix + "... (truncated)")
                    return
                last = i == len(entries) - 1
                lines.append(f"{prefix}{'└── ' if last else '├── '}{e.name}{'/' if e.is_dir() else ''}")
                if e.is_dir():
                    walk(e, prefix + ("    " if last else "│   "), depth + 1)

        walk(d, "", 1)
        return "\n".join(lines)

    def get_file_info(self, path: str) -> str:
        p = self._resolve(path)
        if not p.exists():
            raise ToolError(f"'{path}' does not exist.")
        st = p.stat()
        fmt = lambda ts: datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
        info = {
            "path": self._rel(p),
            "type": "directory" if p.is_dir() else "file",
            "size": _human_size(st.st_size) if p.is_file() else f"{sum(1 for _ in p.iterdir())} items",
            "mime_type": (mimetypes.guess_type(p.name)[0] or "unknown") if p.is_file() else "-",
            "created": fmt(getattr(st, "st_birthtime", st.st_ctime)),
            "modified": fmt(st.st_mtime),
            "permissions": oct(st.st_mode)[-3:],
        }
        return "\n".join(f"{k}: {v}" for k, v in info.items())

    # ---------- filtering shared by search and bulk tools ----------
    # Date/size filtering happens here in code, never in the model: small
    # models can't reliably compare hundreds of dates and will guess.

    def _find(self, pattern: str = "*", path: str = ".", date: str | None = None,
              date_field: str = "modified",
              larger_than_mb: float | None = None, smaller_than_mb: float | None = None) -> list[Path]:
        # Models often put a folder into the pattern ("Past Questions/*"), but the
        # pattern only matches file NAMES. Move the folder part into path.
        pattern = (pattern or "*").strip()
        if "/" in pattern and "," not in pattern:
            folder, _, name = pattern.rpartition("/")
            if any(c in folder for c in "*?["):
                raise ToolError("pattern matches file names only; put the folder in path, "
                                "e.g. path='Past Questions', pattern='*.pdf'.")
            base = (path or ".").strip()
            path = folder if base in ("", ".") else f"{base.rstrip('/')}/{folder}"
            pattern = name or "*"
        d = self._resolve(path)
        if not d.is_dir():
            raise ToolError(self._not_a_folder(path, d))
        if date_field not in ("modified", "created"):
            raise ToolError("date_field must be 'modified' or 'created'.")
        start, end = _parse_when(date)
        filtered = any(v is not None for v in (start, end, larger_than_mb, smaller_than_mb))

        # "report" -> "*report*"; "*.jpg, *.png" -> two patterns
        patterns = []
        for pat in (pattern or "*").split(","):
            pat = pat.strip().lower() or "*"
            patterns.append(pat if any(c in pat for c in "*?[") else f"*{pat}*")

        found = []
        for p in self._walk(d):
            if not any(fnmatch.fnmatch(p.name.lower(), pat) for pat in patterns):
                continue
            try:
                if p.is_dir():
                    if not filtered:  # folders have no meaningful size/date filter
                        found.append(p)
                    continue
                st = p.stat()
            except OSError:
                continue
            when = datetime.fromtimestamp(_timestamp(st, date_field))
            size_mb = st.st_size / 1_048_576
            if (start and when < start) or (end and when >= end):
                continue
            if (larger_than_mb is not None and size_mb < larger_than_mb) or \
               (smaller_than_mb is not None and size_mb > smaller_than_mb):
                continue
            found.append(p)
        return sorted(found, key=lambda p: self._rel(p).lower())

    def _describe(self, p: Path, date_field: str = "modified") -> str:
        if p.is_dir():
            return self._rel(p) + "/"
        st = p.stat()
        day = datetime.fromtimestamp(_timestamp(st, date_field)).strftime("%Y-%m-%d")
        return f"{self._rel(p)}  ({_human_size(st.st_size)}, {date_field} {day})"

    def search_files(self, pattern: str = "*", path: str = ".", date: str | None = None,
                     date_field: str = "modified",
                     larger_than_mb: float | None = None, smaller_than_mb: float | None = None) -> str:
        note = ""
        try:
            _parse_when(date)
        except ToolError:
            # Small models sometimes add a nonsense date ("never", "any") to a plain
            # search. Searching is harmless, so ignore it. (Bulk delete/move stay
            # strict: dropping a filter there would select more files.)
            note, date = f" (ignored date '{date}': not a date)", None
        found = self._find(pattern, path, date, date_field, larger_than_mb, smaller_than_mb)
        if not found:
            return f"Found 0 items matching '{pattern}' with these filters{note}."
        lines = [f"Found {len(found)} item(s){note}:"]
        lines += [self._describe(p, date_field) for p in found[:MAX_RESULTS]]
        if len(found) > MAX_RESULTS:
            lines.append(f"... and {len(found) - MAX_RESULTS} more (showing first {MAX_RESULTS})")
        return "\n".join(lines)

    # ---------- 2. reading ----------

    def read_file(self, path: str, start_line: int | None = None, end_line: int | None = None) -> str:
        p = self._resolve(path)
        self._require_text(p, path)
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        start = max(1, start_line or 1)
        end = min(total, end_line or total)
        selected = lines[start - 1:end]
        text = "\n".join(f"{i}: {line}" for i, line in enumerate(selected, start=start))
        if len(text) > MAX_READ_CHARS:
            text = text[:MAX_READ_CHARS] + "\n... (truncated; use start_line/end_line to read more)"
        header = f"[{self._rel(p)} — lines {start}-{end} of {total}]"
        return f"{header}\n{text}" if selected else f"{header}\n(empty)"

    def search_in_files(self, query: str, path: str = ".", file_pattern: str = "*",
                        regex: bool = False, case_sensitive: bool = False) -> str:
        d = self._resolve(path)
        if not d.is_dir():
            raise ToolError(f"'{path}' is not a directory.")
        file_pattern = (file_pattern or "").strip() or "*"
        flags = 0 if case_sensitive else re.IGNORECASE
        try:
            rx = re.compile(query if regex else re.escape(query), flags)
        except re.error as e:
            raise ToolError(f"Invalid regex: {e}")
        def grep(pattern: str) -> list[str]:
            hits = []
            for p in self._walk(d, pattern):
                if not p.is_file() or p.stat().st_size > MAX_SEARCH_FILE_BYTES:
                    continue
                try:
                    if _is_binary(p):
                        continue
                    for n, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                        if rx.search(line):
                            hits.append(f"{self._rel(p)}:{n}: {line.strip()[:200]}")
                            if len(hits) >= MAX_RESULTS:
                                return hits + [f"... truncated at {MAX_RESULTS} matches"]
                except OSError:
                    continue
            return hits

        hits = grep(file_pattern)
        if hits:
            return "\n".join(hits)
        if file_pattern != "*":
            # Small models often carry a file type over from an earlier question
            # ("find PDFs" ... "which file mentions budget?"). Widen automatically.
            hits = grep("*")
            if hits:
                return f"No matches in '{file_pattern}' files, but found in other files:\n" + "\n".join(hits)
        return f"No matches for '{query}' in any file."

    # ---------- 3. writing & editing ----------

    def create_file(self, path: str, content: str = "") -> str:
        p = self._resolve(path)
        if p.exists():
            raise ToolError(f"'{path}' already exists. Use write_file to overwrite or edit_file to change it.")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"Created {self._rel(p)} ({_human_size(p.stat().st_size)})."

    def write_file(self, path: str, content: str) -> str:
        p = self._resolve(path)
        if p.is_dir():
            raise ToolError(f"'{path}' is a directory.")
        existed = p.exists()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"{'Overwrote' if existed else 'Created'} {self._rel(p)} ({_human_size(p.stat().st_size)})."

    def append_to_file(self, path: str, content: str) -> str:
        p = self._resolve(path)
        if p.exists():
            self._require_text(p, path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write(content)
        return f"Appended {len(content)} characters to {self._rel(p)}."

    def edit_file(self, path: str, old_text: str, new_text: str) -> str:
        p = self._resolve(path)
        self._require_text(p, path)
        text = p.read_text(encoding="utf-8")
        count = text.count(old_text)
        if not old_text or count == 0:
            raise ToolError("old_text was not found in the file. Read the file first and copy the text exactly.")
        if count > 1:
            raise ToolError(f"old_text appears {count} times. Include more surrounding text so it is unique.")
        p.write_text(text.replace(old_text, new_text, 1), encoding="utf-8")
        return f"Edited {self._rel(p)}."

    # ---------- 4. file operations ----------

    def create_directory(self, path: str) -> str:
        p = self._resolve(path)
        if p == self.root:
            raise ToolError("Give the new folder's name in path, e.g. path='Archive' or path='photos/screenshots'.")
        if p.exists():
            raise ToolError(f"'{path}' already exists.")
        p.mkdir(parents=True)
        return f"Created directory {self._rel(p)}/."

    def copy(self, source: str, destination: str) -> str:
        src, dst = self._resolve(source), self._resolve(destination)
        if not src.exists():
            raise ToolError(f"'{source}' does not exist.")
        if dst.is_dir():
            dst = dst / src.name
        if dst.exists():
            raise ToolError(f"'{self._rel(dst)}' already exists.")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
        return f"Copied {self._rel(src)} -> {self._rel(dst)}."

    def _move_target(self, source: str, destination: str) -> tuple[Path, Path]:
        """Validate a move and return (src, final destination). Shared with
        needs_confirmation so the user is never asked about a move that can't work."""
        src, dst = self._resolve(source), self._resolve(destination)
        if not src.exists():
            raise ToolError(f"'{source}' does not exist.")
        if src == self.root:
            raise ToolError("Can't move the workspace root.")
        if dst.is_dir():
            dst = dst / src.name
        if dst == src:
            raise ToolError(f"'{source}' is already there. To change its name, use the rename tool.")
        if dst.exists():
            raise ToolError(f"'{self._rel(dst)}' already exists.")
        if src.is_dir() and src in dst.parents:
            raise ToolError("Can't move a folder into itself.")
        return src, dst

    def move(self, source: str, destination: str) -> str:
        src, dst = self._move_target(source, destination)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        return f"Moved {self._rel(src)} -> {self._rel(dst)}."

    def rename(self, path: str, new_name: str) -> str:
        p = self._resolve(path)
        if not p.exists():
            raise ToolError(f"'{path}' does not exist.")
        if p == self.root:
            raise ToolError("Can't rename the workspace root.")
        new_name = (new_name or "").strip()
        if not new_name or "/" in new_name or new_name in (".", ".."):
            raise ToolError("new_name must be just the new name, e.g. 'report_final.txt'. Use move to change folders.")
        if p.is_file() and p.suffix and not Path(new_name).suffix:
            new_name += p.suffix  # "rename ideas.txt to project" -> project.txt
        target = p.with_name(new_name)
        if target.exists():
            raise ToolError(f"'{self._rel(target)}' already exists.")
        p.rename(target)
        return f"Renamed {self._rel(p)} -> {self._rel(target)}."

    def delete(self, path: str) -> str:
        p = self._resolve(path)
        if not p.exists():
            raise ToolError(f"'{path}' does not exist.")
        if p == self.root:
            raise ToolError("Can't delete the workspace root.")
        self._to_trash(p)
        return f"Moved {self._rel(p)} to the trash. It can be brought back with restore."

    # ---------- trash ----------
    # Deleted items go to .trash/ with a timestamp prefix; .trash/index.json
    # remembers where each one came from so restore can put it back.

    def _trash_index(self) -> dict:
        try:
            return json.loads((self.root / TRASH_DIR / TRASH_INDEX).read_text())
        except (OSError, ValueError):
            return {}

    def _save_trash_index(self, index: dict) -> None:
        (self.root / TRASH_DIR / TRASH_INDEX).write_text(json.dumps(index, indent=1))

    def _to_trash(self, p: Path) -> Path:
        trash = self.root / TRASH_DIR
        trash.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        target, n = trash / f"{stamp}_{p.name}", 1
        while target.exists():  # same name from different folders in the same second
            n += 1
            target = trash / f"{stamp}_{n}_{p.name}"
        original = self._rel(p)
        shutil.move(str(p), str(target))
        index = self._trash_index()
        index[target.name] = {"original": original, "deleted": datetime.now().strftime("%Y-%m-%d %H:%M")}
        self._save_trash_index(index)
        return target

    def _trash_items(self) -> list[tuple[str, str, str]]:
        """(trash name, original path, deleted time), newest first."""
        trash = self.root / TRASH_DIR
        if not trash.is_dir():
            return []
        index = self._trash_index()
        items = []
        for p in trash.iterdir():
            if p.name == TRASH_INDEX:
                continue
            info = index.get(p.name, {})
            original = info.get("original") or re.sub(r"^\d{8}-\d{6}_(\d+_)?", "", p.name)
            items.append((p.name, original, info.get("deleted", p.name[:15])))
        return sorted(items, key=lambda i: i[0], reverse=True)

    def list_trash(self) -> str:
        items = self._trash_items()
        if not items:
            return "The trash is empty."
        lines = [f"{len(items)} item(s) in the trash (newest first):"]
        lines += [f"{original}  (deleted {when})" for _, original, when in items[:MAX_RESULTS]]
        return "\n".join(lines)

    def restore(self, name: str) -> str:
        wanted = (name or "").strip().strip("/").lower()
        if not wanted:
            raise ToolError("Give the name of the file or folder to restore. Use list_trash to see what's there.")
        items = self._trash_items()
        match = next((i for i in items if wanted in (i[1].lower(), i[0].lower())), None) or \
            next((i for i in items if Path(i[1]).name.lower() == Path(wanted).name), None)
        if not match:
            names = ", ".join(i[1] for i in items[:20]) or "nothing"
            raise ToolError(f"'{name}' is not in the trash. The trash has: {names}.")
        trash_name, original, _ = match
        dst = self._resolve(original)
        if dst.exists():
            raise ToolError(f"Can't restore: '{original}' already exists. Rename or move that first.")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(self.root / TRASH_DIR / trash_name), str(dst))
        index = self._trash_index()
        index.pop(trash_name, None)
        self._save_trash_index(index)
        return f"Restored {original} from the trash."

    # ---------- 5. bulk operations (use the same filters as search_files) ----------

    def _bulk_files(self, **filters) -> list[Path]:
        return [p for p in self._find(**filters) if p.is_file()]

    def delete_matching(self, pattern: str, path: str = ".", date: str | None = None,
                        date_field: str = "modified",
                        larger_than_mb: float | None = None, smaller_than_mb: float | None = None) -> str:
        files = self._bulk_files(pattern=pattern, path=path, date=date,
                                 date_field=date_field, larger_than_mb=larger_than_mb, smaller_than_mb=smaller_than_mb)
        if not files:
            return "No files matched these filters. Nothing was deleted."
        names = [self._rel(p) for p in files]
        for p in files:
            self._to_trash(p)
        return _summarize(f"Moved {len(files)} file(s) to trash ({TRASH_DIR}/):", names)

    def move_matching(self, pattern: str, destination: str, path: str = ".", date: str | None = None,
                      date_field: str = "modified",
                      larger_than_mb: float | None = None, smaller_than_mb: float | None = None) -> str:
        dst = self._resolve(destination)
        if dst.exists() and not dst.is_dir():
            raise ToolError(f"'{destination}' is a file, not a folder.")
        files = self._bulk_files(pattern=pattern, path=path, date=date,
                                 date_field=date_field, larger_than_mb=larger_than_mb, smaller_than_mb=smaller_than_mb)
        files = [p for p in files if p.parent != dst]  # already there
        if not files:
            return "No files matched these filters. Nothing was moved."
        dst.mkdir(parents=True, exist_ok=True)
        moved, skipped = [], []
        for p in files:
            target = dst / p.name
            if target.exists():
                skipped.append(self._rel(p))
                continue
            shutil.move(str(p), str(target))
            moved.append(self._rel(p))
        result = _summarize(f"Moved {len(moved)} file(s) into {self._rel(dst)}/:", moved)
        if skipped:
            result += "\n" + _summarize(f"Skipped {len(skipped)} (a file with that name already exists there):", skipped)
        return result

    # ---------- 6. duplicates (by content, never by name) ----------

    def _duplicate_groups(self, path: str = ".", pattern: str = "*") -> list[list[Path]]:
        """Groups of files with byte-identical content, each sorted so the copy
        to KEEP is first. Cheap filters first: same size, then a hash of the first
        64 KB, then a full hash, so unique files are never fully read."""
        d = self._resolve(path)
        if not d.is_dir():
            raise ToolError(f"'{path}' is not a directory.")
        by_size: dict[int, list[Path]] = {}
        for p in self._find(pattern=pattern, path=path):
            parts = p.relative_to(self.root).parts
            # Hidden/system files and code/tool folders hold identical files on purpose
            # (venv/bin/pip == pip3, many empty __init__.py); deleting them breaks things.
            if any(part.startswith(".") or part in DUPLICATE_SKIP_DIRS for part in parts):
                continue
            if p.is_symlink() or not p.is_file():
                continue
            try:
                size = p.stat().st_size
            except OSError:
                continue
            if size > 0:  # empty files are all "identical" but not real duplicates
                by_size.setdefault(size, []).append(p)

        def digest(p: Path, limit: int | None) -> str | None:
            h = hashlib.sha256()
            try:
                with p.open("rb") as f:
                    if limit:
                        h.update(f.read(limit))
                    else:
                        for chunk in iter(lambda: f.read(1 << 20), b""):
                            h.update(chunk)
            except OSError:
                return None
            return h.hexdigest()

        groups = []
        for same_size in by_size.values():
            if len(same_size) < 2:
                continue
            for limit in (65536, None):  # quick pass, then full pass
                buckets: dict[str, list[Path]] = {}
                for p in same_size:
                    if (h := digest(p, limit)) is not None:
                        buckets.setdefault(h, []).append(p)
                same_size = [p for b in buckets.values() if len(b) > 1 for p in b]
                if limit is None:
                    groups += [b for b in buckets.values() if len(b) > 1]
        for g in groups:
            g.sort(key=self._keep_rank)
        return sorted(groups, key=lambda g: self._rel(g[0]).lower())

    def _keep_rank(self, p: Path) -> tuple:
        """Lower = more likely the original: no copy marker in the name
        ("x (1).pdf", "x copy.jpg", "x - Copy.txt", "Copy of x"), then oldest,
        then fewest folders deep, then shortest name."""
        stem = p.stem.lower()
        marked = bool(re.search(r"(\(\d+\)|[ _-]copy( \d+)?|^copy of .+)$", stem))
        try:
            mtime = p.stat().st_mtime
        except OSError:
            mtime = float("inf")
        rel = self._rel(p)
        return (marked, mtime, rel.count("/"), len(p.name), rel.lower())

    def _duplicate_plan(self, path: str, pattern: str, across_folders: bool):
        """Return (plan, skipped): plan = [(keep, [copies to delete])].
        By default only copies in the SAME folder as the kept file are deleted;
        identical files in other folders are usually kept there on purpose."""
        plan, skipped = [], 0
        for g in self._duplicate_groups(path, pattern):
            if across_folders:
                plan.append((g[0], g[1:]))
                continue
            by_folder: dict[Path, list[Path]] = {}
            for f in g:  # g is already in keep order, so each folder's list is too
                by_folder.setdefault(f.parent, []).append(f)
            for files in by_folder.values():
                if len(files) > 1:
                    plan.append((files[0], files[1:]))
            skipped += len(by_folder) - 1  # one identical file per extra folder, left alone
        return sorted(plan, key=lambda kd: self._rel(kd[0]).lower()), skipped

    def _describe_plan(self, plan, limit: int = 50) -> list[str]:
        lines = []
        for keep, dups in plan[:limit]:
            lines.append(f"{self._rel(keep)}  ({_human_size(keep.stat().st_size)})  <- keep")
            lines += [f"    {self._rel(p)}  <- duplicate" for p in dups]
        if len(plan) > limit:
            lines.append(f"... and {len(plan) - limit} more group(s)")
        return lines

    def find_duplicates(self, path: str = ".", pattern: str = "*", across_folders: bool = False) -> str:
        plan, skipped = self._duplicate_plan(path, pattern, across_folders)
        note = (f"\n({skipped} identical file(s) in OTHER folders were left alone. To include them, "
                "ask to remove duplicates across folders.)" if skipped else "")
        if not plan:
            return "No duplicate files found in the same folder." + note if skipped else \
                "No duplicate files found (no two files have identical content)."
        extra = sum(len(d) for _, d in plan)
        freed = sum(p.stat().st_size for _, d in plan for p in d)
        header = (f"Found {extra} duplicate cop(ies) in {len(plan)} group(s); deleting them would free "
                  f"{_human_size(freed)}. Nothing was deleted.")
        return "\n".join([header] + self._describe_plan(plan)) + note

    def delete_duplicates(self, path: str = ".", pattern: str = "*", across_folders: bool = False) -> str:
        plan, _ = self._duplicate_plan(path, pattern, across_folders)
        if not plan:
            return "No duplicate files found. Nothing was deleted."
        removed, freed = [], 0
        for _, dups in plan:
            for p in dups:
                freed += p.stat().st_size
                removed.append(self._rel(p))
                self._to_trash(p)
        return _summarize(f"Moved {len(removed)} duplicate(s) to the trash, freed {_human_size(freed)}. "
                          f"Kept one copy of each ({len(plan)} file(s) kept):", removed)

    # ---------- dispatch ----------

    def needs_confirmation(self, name: str, args: dict) -> str | None:
        """Return a human-readable description if this call should be approved first."""
        try:
            fn = getattr(self, name, None) if name in TOOL_NAMES else None
            a = self._coerce(fn, args) if fn else args
            if name == "delete":
                p = self._resolve(a.get("path"))
                if not p.exists() or p == self.root:
                    return None  # the call will fail without changing anything
                return f"Delete '{self._rel(p)}'{'/ (folder and everything in it)' if p.is_dir() else ''} (moves it to trash)"
            if name == "move":
                try:
                    src, dst = self._move_target(a.get("source"), a.get("destination"))
                except ToolError:
                    return None  # the call will fail without changing anything
                return f"Move '{self._rel(src)}' -> '{self._rel(dst)}'"
            if name == "write_file" and self._resolve(a.get("path")).exists():
                return f"Overwrite existing file '{a.get('path')}'"
            if name == "delete_duplicates":
                plan, _ = self._duplicate_plan(a.get("path", "."), a.get("pattern", "*"),
                                               bool(a.get("across_folders", False)))
                if not plan:
                    return None  # nothing to do; the tool will say so
                extra = sum(len(d) for _, d in plan)
                where = "in ALL folders" if a.get("across_folders") else "in the same folder as the kept copy"
                return "\n".join([f"Delete these {extra} duplicate(s) {where} (to trash), keeping one of each:"]
                                 + ["  " + line for line in self._describe_plan(plan, limit=25)])
            if name in ("delete_matching", "move_matching"):
                filters = {k: v for k, v in a.items() if k != "destination"}
                try:
                    files = [self._rel(p) for p in self._bulk_files(**filters)]
                except ToolError:
                    return None  # e.g. the folder doesn't exist: the call fails without changing anything
                if not files:
                    return None  # nothing to do; the tool will say so
                action = ("Delete (to trash)" if name == "delete_matching"
                          else f"Move into '{a.get('destination')}'")
                return _summarize(f"{action} these {len(files)} file(s):", files, limit=40)
        except (ToolError, TypeError):
            if name in ("delete", "move", "write_file", "delete_matching", "move_matching", "delete_duplicates"):
                return f"Run {name} with {args}"  # couldn't preview it; still ask
            return None
        return None

    @staticmethod
    def _coerce(fn, args: dict) -> dict:
        """Small models add extra keys and send numbers/bools/nulls as strings."""
        params = inspect.signature(fn).parameters
        clean = {}
        unknown = [k for k, v in args.items() if k not in params and v not in (None, "")]
        if unknown:
            raise ToolError(f"Unknown argument(s) {unknown}. Valid arguments: {list(params)}.")
        for k, v in args.items():
            if k not in params:
                continue
            ann, default = str(params[k].annotation), params[k].default
            if isinstance(v, str):
                s = v.strip()
                if default is None and s.lower() in ("", "null", "none"):
                    v = None
                elif "bool" in ann:
                    v = s.lower() in ("true", "1", "yes")
                elif "int" in ann and s.lstrip("-").isdigit():
                    v = int(s)
                elif "float" in ann:
                    try:
                        v = float(s)
                    except ValueError:
                        pass
            clean[k] = v
        return clean

    def run(self, name: str, args: dict) -> str:
        fn = getattr(self, name, None) if name in TOOL_NAMES else None
        if fn is None:
            return f"Error: unknown tool '{name}'."
        try:
            clean = self._coerce(fn, args)
            return fn(**clean)
        except ToolError as e:
            return f"Error: {e}"
        except TypeError as e:
            return f"Error: bad arguments for {name}: {e}"
        except OSError as e:
            return f"Error: {e.strerror or e}"


# ---------- schemas sent to the model ----------

def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


_PATH = {"type": "string", "description": "Path relative to the workspace root. Use '.' for the root."}
_PATTERN = {"type": "string",
            "description": "File NAME pattern: '*.pdf', 'invoice', '*.jpg, *.png', or '*' for all files. "
                           "Put folders in path, not here (path='Past Questions', pattern='*')."}
_FILTERS = {
    "date": {"type": "string", "description": "Optional date condition in the user's words, e.g. 'before 2026-05-01', "
             "'after 2026-05-01', 'this month', 'last 7 days', 'older than 30 days', '2026-11-01 to 2026-11-15'. "
             "Write month names as YYYY-MM-DD. Do NOT calculate dates yourself."},
    "date_field": {"type": "string", "enum": ["modified", "created"],
                   "description": "Which date to filter on. Use 'created' if the user says created/downloaded/added. Default 'modified'."},
    "larger_than_mb": {"type": "number", "description": "Files bigger than this many MB."},
    "smaller_than_mb": {"type": "number", "description": "Files smaller than this many MB."},
}

_ACROSS = {"type": "boolean", "description": "Leave out (false) unless the user explicitly asks to remove copies "
           "that are in DIFFERENT folders. By default only copies in the same folder count."}

TOOL_SCHEMAS = [
    _tool("list_directory", "List files and folders in a directory with size and modified date.",
          {"path": _PATH, "show_hidden": {"type": "boolean", "description": "Include dotfiles."}}, []),
    _tool("tree", "Show the folder structure as a tree.",
          {"path": _PATH, "max_depth": {"type": "integer", "description": "How many levels deep (default 3)."}}, []),
    _tool("get_file_info", "Get metadata for a file or folder: size, type, created/modified time, permissions.",
          {"path": _PATH}, ["path"]),
    _tool("search_files", "Find files AND folders by name, date and size, in all subfolders. Returns each file's size and date. "
          "Use it to check whether a file or folder exists anywhere (e.g. pattern 'personal'). "
          "ALWAYS use the date/size filters here instead of judging dates yourself.",
          {"pattern": _PATTERN, "path": _PATH, **_FILTERS}, ["pattern"]),
    _tool("read_file", "Read a text file. Returns numbered lines. Use start_line/end_line for large files.",
          {"path": _PATH, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}}, ["path"]),
    _tool("search_in_files", "Search inside text files for a word or regex. Returns file:line: text for each match.",
          {"query": {"type": "string"}, "path": _PATH,
           "file_pattern": {"type": "string", "description": "Optional. Leave out to search ALL files. Only set it if the user names a file type."},
           "regex": {"type": "boolean"}, "case_sensitive": {"type": "boolean"}}, ["query"]),
    _tool("create_file", "Create a new file. Fails if it already exists.",
          {"path": _PATH, "content": {"type": "string"}}, ["path", "content"]),
    _tool("write_file", "Write content to a file, replacing everything in it. Creates the file if missing.",
          {"path": _PATH, "content": {"type": "string"}}, ["path", "content"]),
    _tool("append_to_file", "Add content to the end of a file.",
          {"path": _PATH, "content": {"type": "string"}}, ["path", "content"]),
    _tool("edit_file", "Replace one exact piece of text in a file. old_text must match exactly once; read the file first.",
          {"path": _PATH, "old_text": {"type": "string"}, "new_text": {"type": "string"}},
          ["path", "old_text", "new_text"]),
    _tool("create_directory", "Create a new folder (and any missing parent folders).",
          {"path": _PATH}, ["path"]),
    _tool("copy", "Copy a file or folder. If destination is an existing folder, copies into it.",
          {"source": _PATH, "destination": _PATH}, ["source", "destination"]),
    _tool("rename", "Rename a file or folder (it stays in the same folder).",
          {"path": _PATH, "new_name": {"type": "string", "description": "Just the new name, e.g. 'project_ideas.txt'."}},
          ["path", "new_name"]),
    _tool("move", "Move a file or folder to another folder. If destination is an existing folder, moves into it.",
          {"source": _PATH, "destination": _PATH}, ["source", "destination"]),
    _tool("delete", "Delete ONE file, or ONE whole folder with everything inside it, by moving it to the trash. "
          "Use this to delete a folder.",
          {"path": _PATH}, ["path"]),
    _tool("list_trash", "List what is in the trash (deleted items that can be restored).", {}, []),
    _tool("restore", "Bring a deleted file or folder back from the trash to where it was.",
          {"name": {"type": "string", "description": "Name or original path of the deleted item, e.g. 'notes.txt'."}},
          ["name"]),
    _tool("find_duplicates", "Find files with IDENTICAL content (true duplicates, compared byte by byte, not by name). "
          "Shows which copy would be kept. Changes nothing.",
          {"path": _PATH, "pattern": {"type": "string", "description": "Optional, e.g. '*.pdf' to only check PDFs."},
           "across_folders": _ACROSS}, []),
    _tool("delete_duplicates", "Delete duplicate files: keeps one copy of each group of identical files and moves "
          "the extra copies to trash. The user sees the list and approves it.",
          {"path": _PATH, "pattern": {"type": "string", "description": "Optional, e.g. '*.pdf' to only check PDFs."},
           "across_folders": _ACROSS}, []),
    _tool("delete_matching", "Delete MANY files at once that match a name pattern and optional date/size filters "
          "(e.g. all PDFs modified before a date). Moves them to trash. The user sees the exact list and approves it.",
          {"pattern": _PATTERN, "path": _PATH, **_FILTERS}, ["pattern"]),
    _tool("move_matching", "Move MANY files at once that match a name pattern and optional date/size filters into "
          "a destination folder (created if missing). E.g. move all PDFs into 'PDFs'.",
          {"pattern": _PATTERN, "destination": {"type": "string", "description": "Destination folder."},
           "path": _PATH, **_FILTERS}, ["pattern", "destination"]),
]

TOOL_NAMES = {t["function"]["name"] for t in TOOL_SCHEMAS}
