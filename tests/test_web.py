"""Tests of the web UI logic with a scripted fake model (no Ollama, no browser).

    .venv/bin/python tests/test_web.py
"""

import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import httpx  # noqa: E402
from openai import APIConnectionError  # noqa: E402
from test_agent_loop import FakeModel, call, reply  # noqa: E402

import web  # noqa: E402

PASSED, FAILED = [], []


def check(name, condition, detail=""):
    (PASSED if condition else FAILED).append(name)
    print(f"  {'ok  ' if condition else 'FAIL'}  {name}" + ("" if condition else f"\n        {str(detail)[:300]}"))


def session_with(ws, *responses):
    s = web.Session(str(ws))
    s.agent.client = FakeModel(*responses)
    return s


def run(session, message, history=None):
    history = (history or []) + [{"role": "user", "content": message}]
    session.turn = web.Turn(session.agent, message).start()
    return list(web.pump(history, session))


def visible(update):
    return update.get("visible")


def main():
    ws = Path(tempfile.mkdtemp(prefix="file_agent_web_"))
    (ws / "notes.txt").write_text("buy milk\n")
    (ws / "a.pdf").write_text("x")

    s = session_with(ws, reply("Hello!"))
    out = run(s, "hi")
    history, box, approve, deny, files, _ = out[-1]
    check("plain reply shown", history[-1] == {"role": "assistant", "content": "Hello!"}, history)
    check("input re-enabled after reply", box.get("interactive") is True, box)
    check("approve/deny hidden", not visible(approve) and not visible(deny))
    check("turn cleared", s.turn is None)
    check("file panel shows folder", str(ws.resolve()) in files and "notes.txt" in files, files)

    s = session_with(ws, call("search_files", {"pattern": "*.pdf"}), reply("Found a.pdf"))
    out = run(s, "find pdfs")
    history = out[-1][0]
    tool_msgs = [m for m in history if m.get("metadata")]
    check("tool call shown live as its own entry", len(out) == 2 and tool_msgs, [len(out), history])
    check("tool entry has title + real output", "search_files" in tool_msgs[0]["metadata"]["title"]
          and "a.pdf" in tool_msgs[0]["content"], tool_msgs)
    check("input disabled while working", out[0][1].get("interactive") is False)

    s = session_with(ws, call("delete", {"path": "notes.txt"}), reply("Kept it."))
    out = run(s, "delete notes")
    history, box, approve, deny, _, _ = out[-1]
    check("approval stops and shows buttons", visible(approve) and visible(deny) and s.turn is not None)
    check("approval message shows the action", "Approval needed" in history[-1]["content"]
          and "notes.txt" in history[-1]["content"], history[-1])
    s.turn.answers.put(False)
    out = list(web.pump(history, s))
    check("deny: file kept, turn finished", (ws / "notes.txt").exists() and s.turn is None
          and out[-1][0][-1]["content"] == "Kept it.", out[-1][0][-1])

    s = session_with(ws, call("delete", {"path": "notes.txt"}), reply("Deleted."))
    out = run(s, "delete notes")
    s.turn.answers.put(True)
    list(web.pump(out[-1][0], s))
    check("approve: file moved to trash", not (ws / "notes.txt").exists())

    s = web.Session(str(ws))
    s.agent.client = FakeModel(APIConnectionError(request=httpx.Request("POST", "http://localhost:11434")))
    out = run(s, "hi")
    check("connection error shown, not a crash", "Can't reach the model" in out[-1][0][-1]["content"]
          and s.turn is None, out[-1][0][-1])

    demo = web.build(str(ws))
    check("page builds", demo is not None)

    shutil.rmtree(ws)
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
