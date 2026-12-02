"""The agent loop: send the conversation to the model, run any tool calls it
asks for, feed the results back, and repeat until it answers in plain text.

This module has no terminal I/O so the same Agent can sit behind a CLI,
a web UI, or an API.
"""

import json
import re
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

from openai import OpenAI


from config import Settings
from tools import TOOL_NAMES, TOOL_SCHEMAS, FileTools

MAX_STEPS = 15              # tool-call rounds per user message
MAX_TOOL_RESULT_CHARS = 12_000
CHARS_PER_TOKEN = 3         # conservative estimate; real English is ~3.5-4
REPLY_RESERVE_TOKENS = 1024
MAX_HISTORY_TURNS = 4       # earlier questions kept; small models get confused by long histories
OLD_RESULT = "Older tool result removed to save space."
# Appended to tool results. Small models weigh the most recent text most: without
# DONE_HINT a model that can see the tools keeps calling them after the job is done.
# Plain sentences, not [bracketed notes], because the model starts imitating those.
DONE_HINT = ("\n\nNext step: if this completes the user's request, reply to the user now in plain words "
             "using this result. Call another tool only if the request still needs it.")
BAD_JSON_NUDGE = "That tool call was not valid JSON. Call the tool again with valid JSON."
META_NUDGE = "Reply to me directly in plain words, or call a tool if needed."
ERROR_HINT = "\n\nNext step: fix the arguments and call the tool again, or tell the user what went wrong."

SYSTEM_PROMPT = """You are a file assistant. You manage files inside the user's workspace folder using the provided tools.

Rules:
- All paths are relative to the workspace root. "." means the root.
- Look before you act: list or search to find files, and read a file before editing it.
- Only report what tools actually return. Never invent file names, contents, dates or sizes.
- Today is {today}.
- To find, delete or move files by date or size, use search_files, delete_matching or move_matching with
  the `date` filter (the user's own words, e.g. "before 2026-05-01", "this month") and/or
  larger_than_mb / smaller_than_mb. Never compare dates or sizes yourself.
- Only pass the filters the user asked for. Leave every other optional argument out.
- For many files at once use delete_matching / move_matching, not one call per file.
- To delete a whole folder, use delete with the folder's path. To work on files inside a folder,
  put the folder in path and the file name pattern in pattern.
- If a tool returns an error, explain it or try another approach.
- If the user declines an action, do not retry it.
- For greetings or general questions, just answer; don't call tools.
- To rename, use rename. To bring back something deleted, use list_trash and restore.
- For duplicate files use find_duplicates / delete_duplicates (they compare contents).
  Never use delete_matching with names like '(1)' to remove duplicates.
- To check if a file or folder exists anywhere, use search_files (list_directory only shows one folder).
- Every new question is a fresh request: don't reuse file types or filters from earlier questions
  unless the user refers to them.
- Do ONLY what the user asked. As soon as the request is done, stop calling tools and reply in plain text.
  Never delete, move, or change anything the user did not ask about.
- When a tool returns files, name them in your answer (if more than 30, name 30 and say how many more).
- Keep answers short. After changing files, say exactly what changed."""

# Words that show the user actually asked for a date or size filter. Small models
# copy filters from earlier questions ("move all PDFs" after "delete PDFs before May"
# became "move PDFs before May"), so a filter the request never mentions is sent back.
DATE_WORDS = re.compile(r"\d|today|yesterday|week|month|year|\bdays?\b|ago|\bold|\bnew|recent|latest|since|"
                        r"before|after|until|created|modified|dated?\b|jan|feb|mar|apr|may|jun|jul|aug|sep|"
                        r"oct|nov|dec", re.IGNORECASE)
SIZE_WORDS = re.compile(r"\d|\b[kmg]b\b|byte|big|large|small|huge|tiny|size|heavy|space", re.IGNORECASE)
FILTER_TOOLS = {"search_files", "delete_matching", "move_matching"}

ConfirmFn = Callable[[str], bool]
ToolEventFn = Callable[[str, dict, str], None]


def _tokens(obj) -> int:
    return len(json.dumps(obj, ensure_ascii=False)) // CHARS_PER_TOKEN


def _recover_tool_call(text: str) -> tuple[str, dict] | None:
    """Small models sometimes write a tool call as plain text with broken JSON,
    e.g. {"name":"search_files","parameters{"pattern":"*.pdf"}}. Ollama then
    can't parse it and returns it as the answer. Try to repair it."""
    start = re.search(r'\{\s*"(?:type"\s*:\s*"function"\s*,\s*")?name"', text)
    if not start:
        return None
    text = text[start.start():]  # drop any narration before the JSON
    name = re.search(r'"name"\s*:\s*"(\w+)"', text)
    if not name or name[1] not in TOOL_NAMES:
        return None
    m = re.search(r'"(?:parameters|arguments)"?\s*:?\s*(\{)', text)
    if not m:
        return name[1], {}
    try:
        args, _ = json.JSONDecoder().raw_decode(text, m.start(1))
        return (name[1], args) if isinstance(args, dict) else None
    except json.JSONDecodeError:
        return None


def _looks_like_tool_call(text: str) -> bool:
    return bool(re.search(r'\{\s*"(?:type|name)"', text)) and any(f'"{n}"' in text for n in TOOL_NAMES)


def _is_meta_note(text: str) -> bool:
    """A reply that is only a bracketed note like "[This is not a tool call...]"."""
    t = text.strip()
    return t.startswith("[") and t.endswith("]") and "\n" not in t


def _strip_thinking(text: str | None) -> str:
    # Reasoning models (qwen3, deepseek-r1) may wrap their thoughts in <think> tags.
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


class Agent:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = OpenAI(base_url=settings.base_url, api_key=settings.api_key)
        self.tools = FileTools(settings.workspace)
        self.reset()

    def set_workspace(self, path: str) -> Path:
        """Point the agent at a different folder and start a fresh conversation."""
        new_root = Path(path).expanduser().resolve()
        if not new_root.is_dir():
            raise ValueError(f"'{path}' is not an existing folder.")
        self.tools = FileTools(new_root)
        self.settings.workspace = new_root
        self.reset()
        return new_root

    def reset(self) -> None:
        today = date.today().strftime("%Y-%m-%d (%A)")
        self.messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT.format(today=today)}]
        self._turn_start = 1

    def chat(self, user_message: str,
             confirm: ConfirmFn = lambda _: False,
             on_tool: ToolEventFn | None = None) -> str:
        """Handle one user message. `confirm` approves risky actions;
        `on_tool(name, args, result)` is called after every tool run."""
        self._trim_history()
        self._turn_start = len(self.messages)
        self.messages.append({"role": "user", "content": user_message})
        try:
            return self._loop(confirm, on_tool)
        except BaseException:
            # Roll back the whole turn so a failed request (network error,
            # Ctrl-C) doesn't leave half a tool exchange in the history.
            del self.messages[self._turn_start:]
            raise

    def _turn_starts(self) -> list[int]:
        return [i for i, m in enumerate(self.messages)
                if m["role"] == "user" and m["content"] not in (BAD_JSON_NUDGE, META_NUDGE)]

    def _trim_history(self) -> None:
        """Keep only the last MAX_HISTORY_TURNS questions, and blank tool results
        from all but the previous one. Old file lists and filters otherwise leak
        into new questions (e.g. a PDF filter reused for "which file mentions X")."""
        starts = self._turn_starts()
        if len(starts) > MAX_HISTORY_TURNS:
            del self.messages[1:starts[-MAX_HISTORY_TURNS]]
            starts = self._turn_starts()
        if starts:
            for m in self.messages[1:starts[-1]]:
                if m["role"] == "tool":
                    m["content"] = OLD_RESULT

    def _fit_context(self) -> None:
        """Keep the conversation inside the model's context window. Local
        servers like Ollama otherwise silently cut off the *start* of the
        prompt, which is where the instructions and tool definitions live."""
        budget = self.settings.context_tokens - REPLY_RESERVE_TOKENS - _tokens(TOOL_SCHEMAS)
        used = lambda: sum(_tokens(m) for m in self.messages)  # noqa: E731
        if used() <= budget:
            return
        # 1. Blank out tool results from earlier turns, oldest first.
        for m in self.messages[1:self._turn_start]:
            if m["role"] == "tool" and m["content"] != OLD_RESULT:
                m["content"] = OLD_RESULT
                if used() <= budget:
                    return
        # 2. Drop whole earlier turns, oldest first.
        while used() > budget and self._turn_start > 1:
            end = next((i for i in range(2, self._turn_start) if self.messages[i]["role"] == "user"),
                       self._turn_start)
            del self.messages[1:end]
            self._turn_start -= end - 1
        # 3. Still too big: shrink the largest tool results in this turn.
        while used() > budget:
            tool_msgs = [m for m in self.messages[self._turn_start:] if m["role"] == "tool"]
            biggest = max(tool_msgs, key=lambda m: len(m["content"]), default=None)
            if biggest is None or len(biggest["content"]) < 1000:
                return  # nothing left to trim
            half = len(biggest["content"]) // 2
            biggest["content"] = biggest["content"][:half] + "\n... (truncated to fit the context window)"

    def _loop(self, confirm: ConfirmFn, on_tool: ToolEventFn | None) -> str:
        seen_calls: dict[str, int] = {}  # small models sometimes repeat the same call forever
        self._filter_warned: set[str] = set()
        recovered_calls, retried_bad_json, retried_meta = 0, False, False
        for _ in range(MAX_STEPS):
            self._fit_context()
            response = self.client.chat.completions.create(
                model=self.settings.model,
                messages=self.messages,
                tools=TOOL_SCHEMAS,
                temperature=0.2,
            )
            msg = response.choices[0].message
            tool_calls = msg.tool_calls or []
            content = msg.content or ""

            if not tool_calls and (recovered := _recover_tool_call(content)):
                recovered_calls += 1
                tool_calls = [SimpleNamespace(id=f"recovered_{recovered_calls}", function=SimpleNamespace(
                    name=recovered[0], arguments=json.dumps(recovered[1])))]
                content = ""

            self.messages.append({
                "role": "assistant",
                "content": content,
                **({"tool_calls": [
                    {"id": tc.id, "type": "function",
                     "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                    for tc in tool_calls]} if tool_calls else {}),
            })

            if not tool_calls:
                if _looks_like_tool_call(content) and not retried_bad_json:
                    retried_bad_json = True  # one retry, then show whatever comes back
                    self.messages.append({"role": "user", "content": BAD_JSON_NUDGE})
                    continue
                answer = _strip_thinking(content)
                if _is_meta_note(answer) and not retried_meta:
                    retried_meta = True
                    self.messages.append({"role": "user", "content": META_NUDGE})
                    continue
                return answer or "(no response)"

            for tc in tool_calls:
                name = tc.function.name
                key = f"{name}:{json.dumps(self._parse_args(tc.function.arguments), sort_keys=True)}"
                seen_calls[key] = seen_calls.get(key, 0) + 1
                if seen_calls[key] > 2:
                    result = ("You already made this exact call and got the result above. "
                              "Do not repeat it. Answer the user now with what you know.")
                else:
                    result = self._run_tool(name, tc.function.arguments, confirm)
                if on_tool:
                    on_tool(name, self._parse_args(tc.function.arguments) or {}, result)
                hint = ("" if "declined" in result[:40] else
                        ERROR_HINT if result.startswith("Error") else DONE_HINT)
                self.messages.append({"role": "tool", "tool_call_id": tc.id, "content": result + hint})

        return f"Stopped after {MAX_STEPS} tool steps without finishing. Try a more specific request."

    @staticmethod
    def _parse_args(raw) -> dict | None:
        if isinstance(raw, dict):
            return raw
        try:
            args = json.loads(raw or "{}")
            return args if isinstance(args, dict) else None
        except json.JSONDecodeError:
            return None

    def _unrequested_filters(self, name: str, args: dict) -> list[str]:
        """Date/size filters the model added although the user's current request
        never mentions a date or a size."""
        if name not in FILTER_TOOLS:
            return []
        request = self.messages[self._turn_start]["content"]
        extra = []
        if str(args.get("date") or "").strip().lower() not in ("", "none", "null") and not DATE_WORDS.search(request):
            extra.append(f"date={args['date']!r}")
        for key in ("larger_than_mb", "smaller_than_mb"):
            if args.get(key) not in (None, "", "null", "none") and not SIZE_WORDS.search(request):
                extra.append(f"{key}={args[key]!r}")
        return extra

    def _run_tool(self, name: str, raw_args, confirm: ConfirmFn) -> str:
        args = self._parse_args(raw_args)
        if args is None:
            return f"Error: arguments for {name} were not valid JSON."

        extra = self._unrequested_filters(name, args)
        if extra and name not in self._filter_warned:
            self._filter_warned.add(name)  # warn once; if the model insists, let it through
            return (f"Error: the user's request doesn't mention {' or '.join(extra)}. "
                    f"Call {name} again WITHOUT those filters, unless the user really asked for them.")

        question = self.tools.needs_confirmation(name, args)
        if question and not confirm(question):
            return "The user declined this action. Do not retry it; ask what they want instead."

        result = self.tools.run(name, args)
        if len(result) > MAX_TOOL_RESULT_CHARS:
            result = result[:MAX_TOOL_RESULT_CHARS] + "\n... (truncated)"
        return result
