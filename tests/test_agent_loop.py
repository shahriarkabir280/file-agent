"""Tests of the agent loop with a scripted fake model (no Ollama needed).

    .venv/bin/python tests/test_agent_loop.py
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent import DONE_HINT, ERROR_HINT, MAX_HISTORY_TURNS, MAX_STEPS, OLD_RESULT, Agent  # noqa: E402
from config import Settings  # noqa: E402

PASSED, FAILED = [], []


def check(name, condition, detail=""):
    (PASSED if condition else FAILED).append(name)
    print(f"  {'ok  ' if condition else 'FAIL'}  {name}" + ("" if condition else f"\n        {str(detail)[:300]}"))


def reply(text):
    return NS(choices=[NS(message=NS(content=text, tool_calls=None))])


def call(name, args, id="c1"):
    raw = args if isinstance(args, str) else json.dumps(args)
    return NS(choices=[NS(message=NS(content="", tool_calls=[NS(id=id, function=NS(name=name, arguments=raw))]))])


class FakeModel:
    """Returns scripted responses in order; records what it was sent."""
    def __init__(self, *responses):
        self.responses, self.requests = list(responses), []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kwargs):
        self.requests.append(kwargs)
        r = self.responses.pop(0) if self.responses else reply("(script exhausted)")
        if isinstance(r, Exception):
            raise r
        return r


def make_agent(ws, *responses):
    a = Agent(Settings("ollama", "http://unused", "x", "fake", ws))
    a.client = FakeModel(*responses)
    return a


def main():
    ws = Path(tempfile.mkdtemp(prefix="file_agent_loop_"))
    (ws / "notes.txt").write_text("hello\n")

    a = make_agent(ws, reply("Hi there!"))
    check("plain reply, no tools", a.chat("hi") == "Hi there!")
    check("system prompt has today's date", "Today is 20" in a.messages[0]["content"])
    check("tools sent to model", len(a.client.requests[0]["tools"]) == 21)

    a = make_agent(ws, reply("<think>pondering...</think>Answer"))
    check("<think> tags stripped", a.chat("q") == "Answer")

    events = []
    a = make_agent(ws, call("read_file", {"path": "notes.txt"}), reply("It says hello."))
    out = a.chat("read notes", on_tool=lambda n, args, r: events.append((n, r)))
    check("tool call -> result -> final answer", out == "It says hello.")
    check("on_tool callback fired", events and events[0][0] == "read_file" and "hello" in events[0][1], events)
    tool_msg = a.messages[-2]
    check("tool result fed back to model", tool_msg["role"] == "tool" and "hello" in tool_msg["content"], tool_msg)

    asked = []
    a = make_agent(ws, call("delete", {"path": "notes.txt"}), reply("OK, not deleted."))
    a.chat("delete notes", confirm=lambda q: asked.append(q) or False)
    check("confirm asked for delete", asked and "notes.txt" in asked[0], asked)
    check("declined delete leaves file", (ws / "notes.txt").exists())
    check("model told user declined", "declined" in a.messages[-2]["content"])

    a = make_agent(ws, call("delete", {"path": "notes.txt"}), reply("Deleted."))
    a.chat("delete notes", confirm=lambda q: True)
    check("approved delete moves to trash", not (ws / "notes.txt").exists() and any((ws / ".trash").iterdir()))

    a = make_agent(ws, call("list_directory", "{not json"), reply("Sorry."))
    a.chat("list")
    check("invalid JSON args handled", "not valid JSON" in a.messages[-2]["content"], a.messages[-2])

    same = [call("search_files", {"pattern": "x"}, id=f"c{i}") for i in range(5)]
    a = make_agent(ws, *same, reply("Done."))
    a.chat("find x")
    tool_results = [m["content"] for m in a.messages if m["role"] == "tool"]
    check("loop guard kicks in on 3rd identical call",
          "Found" in tool_results[1] and "already made this exact call" in tool_results[2], tool_results)

    looping = [call("list_directory", {"path": "."}, id=f"c{i}") for i in range(MAX_STEPS + 5)]
    a = make_agent(ws, *looping)
    check("stops after MAX_STEPS", "Stopped after" in a.chat("loop forever"))

    a = make_agent(ws, call("list_directory", {}), ConnectionError("network down"))
    before = len(a.messages)
    try:
        a.chat("list")
        raised = False
    except ConnectionError:
        raised = True
    check("error mid-turn is raised", raised)
    check("failed turn rolled back from history", len(a.messages) == before, len(a.messages))

    a = make_agent(ws, reply("one"), reply("two"))
    a.chat("first"); a.reset()
    check("/reset clears history", len(a.messages) == 1)

    other = Path(tempfile.mkdtemp(prefix="file_agent_ws2_"))
    a.set_workspace(str(other))
    check("set_workspace switches root", a.tools.root == other.resolve() and len(a.messages) == 1)
    try:
        a.set_workspace(str(other / "missing"))
        check("set_workspace rejects missing folder", False)
    except ValueError:
        check("set_workspace rejects missing folder", True)

    # broken tool-call JSON written as text (seen from llama3.1 in e2e)
    broken = '{"type":"function","name":"search_files","parameters{"pattern":"*.pdf"}}'
    (ws / "a.pdf").write_text("x")
    a = make_agent(ws, reply(broken), reply("Found a.pdf"))
    events = []
    out = a.chat("find pdfs", on_tool=lambda n, args, r: events.append((n, args)))
    check("broken JSON tool call is repaired and run", events == [("search_files", {"pattern": "*.pdf"})], events)
    check("repaired call not shown as the answer", out == "Found a.pdf", out)

    hopeless = '{"name": "search_files", "parameters": {"pattern": '
    a = make_agent(ws, reply(hopeless), call("search_files", {"pattern": "*.pdf"}), reply("Found a.pdf"))
    out = a.chat("find pdfs")
    check("unrepairable call -> model asked to retry once", out == "Found a.pdf"
          and any("not valid JSON" in m["content"] for m in a.messages if m["role"] == "user"), out)

    a = make_agent(ws, reply(hopeless), reply(hopeless))
    out = a.chat("find pdfs")
    check("retries only once (no endless loop)", out.strip() == hopeless.strip() and len(a.client.requests) == 2)

    a = make_agent(ws, reply('{"note": "plain JSON answer, not a tool"}'))
    check("ordinary JSON text left alone", a.chat("give json") == '{"note": "plain JSON answer, not a tool"}')

    # exact broken outputs seen in the user's session
    (ws / "q3.txt").write_text("Status: draft\n")
    embedded = ('The file q3.txt has the following content:\nStatus: draft\n\n'
                '{"name": "edit_file", "parameters": {"new_text":"final","old_text":"draft","path":"q3.txt"}}')
    a = make_agent(ws, reply(embedded), reply("Changed draft to final."))
    out = a.chat("change draft to final")
    check("tool call after narration is run", (ws / "q3.txt").read_text() == "Status: final\n" and out == "Changed draft to final.", out)

    a = make_agent(ws, reply("[This is not a tool call. The user has declined the action.]"), reply("Nothing to restore."))
    check("bracketed meta reply retried once", a.chat("restore x") == "Nothing to restore.")

    a = make_agent(ws, call("read_file", {"path": "q3.txt"}), reply("ok"))
    a.chat("read q3")
    check("success result gets done hint", a.messages[-2]["content"].endswith(DONE_HINT))
    a = make_agent(ws, call("read_file", {"path": "missing.txt"}), reply("not found"))
    a.chat("read missing")
    check("error result gets fix hint", a.messages[-2]["content"].endswith(ERROR_HINT))
    check("hints have no [brackets] to imitate", "[" not in DONE_HINT + ERROR_HINT)

    a = make_agent(ws, *[reply(f"answer {i}") for i in range(10)])
    for i in range(10):
        a.chat(f"question {i}")
    users = [m["content"] for m in a.messages if m["role"] == "user"]
    check("history keeps only recent questions", users == [f"question {i}" for i in range(10 - MAX_HISTORY_TURNS - 1, 10)], users)
    a = make_agent(ws, call("list_directory", {}, id="x1"), reply("one"), call("list_directory", {}, id="x2"), reply("two"),
                   reply("three"))
    a.chat("q1"); a.chat("q2"); a.chat("q3")
    tool_msgs = [m["content"] for m in a.messages if m["role"] == "tool"]
    check("old tool results blanked, previous kept", tool_msgs[0] == OLD_RESULT and tool_msgs[1] != OLD_RESULT, tool_msgs)

    # filters copied from an earlier question are sent back (step 22 of the user's session)
    for n in ("a.pdf", "b.pdf"):
        (ws / n).write_text("x")
    a = make_agent(ws, call("move_matching", {"pattern": "*.pdf", "destination": "P", "date": "before 2026-05-01"}, id="m1"),
                   call("move_matching", {"pattern": "*.pdf", "destination": "P"}, id="m2"), reply("Moved."))
    a.chat("Move all PDF files into a folder called P", confirm=lambda q: True)
    tool_msgs = [m["content"] for m in a.messages if m["role"] == "tool"]
    check("unrequested date filter sent back", "doesn't mention date='before 2026-05-01'" in tool_msgs[0], tool_msgs)
    check("retry without filter moves all", (ws / "P/a.pdf").exists() and (ws / "P/b.pdf").exists())

    (ws / "c.pdf").write_text("x"); set_old = (ws / "c.pdf")
    a = make_agent(ws, call("search_files", {"pattern": "*.pdf", "date": "before 2026-05-01"}), reply("ok"))
    a.chat("Find pdf files modified before 2026-05-01")
    check("requested date filter allowed", a.messages[-2]["content"].startswith("Found"), a.messages[-2]["content"][:80])

    a = make_agent(ws, call("search_files", {"pattern": "*", "larger_than_mb": 1}), reply("ok"))
    a.chat("List files bigger than 1 MB")
    check("requested size filter allowed", a.messages[-2]["content"].startswith("Found"))

    a = make_agent(ws, call("search_files", {"pattern": "*.pdf", "larger_than_mb": 1}, id="s1"),
                   call("search_files", {"pattern": "*.pdf", "larger_than_mb": 1}, id="s2"), reply("ok"))
    a.chat("Find all PDF files")
    tool_msgs = [m["content"] for m in a.messages if m["role"] == "tool"]
    check("warned once, then allowed if the model insists", "doesn't mention" in tool_msgs[0]
          and tool_msgs[1].startswith("Found"), tool_msgs)

    # context window: long history must be trimmed, never the system prompt or current turn
    from agent import REPLY_RESERVE_TOKENS, _tokens
    from tools import TOOL_SCHEMAS
    (other / "big").mkdir()
    for i in range(300):
        (other / "big" / f"lecture_notes_{i:03}.pdf").write_text("x")
    script = []
    for i in range(6):
        script += [call("search_files", {"pattern": "*.pdf"}, id=f"s{i}"), reply(f"answer {i}")]
    a = make_agent(other, *script)
    a.settings.context_tokens = 8192
    for i in range(6):
        a.chat(f"question {i}")
        budget = 8192 - REPLY_RESERVE_TOKENS - _tokens(TOOL_SCHEMAS)
        sent = a.client.requests[-1]["messages"]
        if sum(_tokens(m) for m in sent) > budget:
            break
    sizes = [sum(_tokens(m) for m in r["messages"]) for r in a.client.requests]
    check("every request fits the context budget", max(sizes) <= budget, f"max {max(sizes)} > {budget}")
    check("system prompt always kept", all(r["messages"][0]["role"] == "system" for r in a.client.requests))
    check("latest question always kept", [m for m in a.messages if m["role"] == "user"][-1]["content"] == "question 5")
    check("history kept valid (tool msgs follow assistant)",
          all(m["role"] != "tool" or a.messages[i - 1]["role"] in ("assistant", "tool") for i, m in enumerate(a.messages)))

    shutil.rmtree(ws); shutil.rmtree(other)
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
