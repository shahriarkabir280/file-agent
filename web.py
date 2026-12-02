"""Web UI for the file agent. Runs on your computer and opens in the browser.

    .venv/bin/python web.py                    # http://127.0.0.1:7860
    .venv/bin/python web.py --workspace demo
    .venv/bin/python web.py --workspace ~/Downloads

It listens on 127.0.0.1 only, so other devices can't reach it: the page can
delete files, and it has no login.
"""

import argparse
import json
import queue
import threading

import gradio as gr
from openai import APIConnectionError, APIError, NotFoundError

from agent import Agent
from config import load_settings
from main import tool_output_lines

POLL_SECONDS = 0.15
CONFIRM_TIMEOUT = 600        # an unanswered approval counts as "no" after 10 minutes
TREE_LINES = 60

EXAMPLES = [
    "What files are in my workspace?",
    "Find all PDF files",
    "Which file mentions budget?",
    "Find duplicate files",
    "List files bigger than 1 MB",
    "Create a folder called Archive",
]


class Turn:
    """One user request, run by the agent in a background thread.

    The agent's confirm() callback blocks until the user clicks Approve or
    Deny, so the agent runs off the UI thread and reports back through a queue."""

    def __init__(self, agent: Agent, message: str):
        self.agent, self.message = agent, message
        self.events: queue.Queue = queue.Queue()    # ("tool", name, args, result) / ("confirm", q) / ("done", text)
        self.answers: queue.Queue = queue.Queue()   # True / False from the Approve / Deny buttons
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> "Turn":
        self.thread.start()
        return self

    def _run(self) -> None:
        try:
            reply = self.agent.chat(self.message, confirm=self._confirm,
                                    on_tool=lambda n, a, r: self.events.put(("tool", n, a, r)))
        except Exception as e:  # noqa: BLE001 - shown to the user instead of crashing the page
            reply = friendly_error(e, self.agent)
        self.events.put(("done", reply))

    def _confirm(self, question: str) -> bool:
        self.events.put(("confirm", question))
        try:
            return self.answers.get(timeout=CONFIRM_TIMEOUT)
        except queue.Empty:
            return False


class Session:
    """Per-browser-tab state: its own agent (conversation + folder)."""

    def __init__(self, workspace: str | None):
        self.agent = Agent(load_settings(workspace=workspace))
        self.turn: Turn | None = None


def friendly_error(e: Exception, agent: Agent) -> str:
    s = agent.settings
    if isinstance(e, APIConnectionError):
        hint = " Is Ollama running? Start it with `ollama serve`." if s.provider == "ollama" else ""
        return f"⚠️ Can't reach the model at {s.base_url}.{hint}"
    if isinstance(e, NotFoundError):
        hint = " Create it once with `ollama create file-agent-llama3.1 -f Modelfile`." if s.provider == "ollama" else ""
        return f"⚠️ Model '{s.model}' not found.{hint}"
    if isinstance(e, APIError):
        return f"⚠️ API error: {e}"
    return f"⚠️ Something went wrong: {e!r}"


def tool_message(name: str, args: dict, result: str) -> dict:
    """A collapsible chat entry showing what the agent actually did."""
    arg_text = ", ".join(f"{k}={json.dumps(v)[:60]}" for k, v in args.items() if k != "content")
    failed = result.startswith("Error")
    body = "\n".join(tool_output_lines(name, result))
    return {"role": "assistant", "content": f"```\n{body}\n```",
            "metadata": {"title": f"{'⚠️' if failed else '🔧'} {name}({arg_text})", "status": "done"}}


def workspace_view(session: Session) -> str:
    tools = session.agent.tools
    tree = tools.tree(".", 2).splitlines()
    if len(tree) > TREE_LINES:
        tree = tree[:TREE_LINES] + [f"... ({len(tree) - TREE_LINES} more)"]
    return f"**Folder:** `{tools.root}`\n\n```\n" + "\n".join(tree) + "\n```"


# ---------- event handlers ----------
# Every handler returns the same outputs, in this order:
#   chatbot, message box, approve button, deny button, workspace panel, session state

def ui(history, session, *, busy: bool, asking: bool = False, clear_box: bool = False):
    box = gr.update(interactive=not busy,
                    placeholder="Working…" if busy else "Ask about your files, e.g. \"find all PDF files\"",
                    **({"value": ""} if clear_box else {}))
    return (history, box, gr.update(visible=asking), gr.update(visible=asking),
            workspace_view(session), session)


def pump(history, session):
    """Show the running turn's events until it finishes or needs approval."""
    turn = session.turn
    while True:
        try:
            kind, *data = turn.events.get(timeout=POLL_SECONDS)
        except queue.Empty:
            continue
        if kind == "tool":
            history.append(tool_message(*data))
            yield ui(history, session, busy=True)
        elif kind == "confirm":
            history.append({"role": "assistant", "content": f"⚠️ **Approval needed**\n```\n{data[0]}\n```"})
            yield ui(history, session, busy=True, asking=True)
            return  # resumes when Approve or Deny is clicked
        else:  # done
            history.append({"role": "assistant", "content": data[0]})
            session.turn = None
            yield ui(history, session, busy=False)
            return


def get_session(session, workspace):
    return session if session is not None else Session(workspace)


def build(workspace: str | None) -> gr.Blocks:
    settings = load_settings(workspace=workspace)

    def submit(message, history, session):
        session = get_session(session, workspace)
        history = history or []
        if not message.strip() or session.turn is not None:
            yield ui(history, session, busy=session.turn is not None)
            return
        history = history + [{"role": "user", "content": message}]
        session.turn = Turn(session.agent, message).start()
        yield ui(history, session, busy=True, clear_box=True)
        yield from pump(history, session)

    def answer(approved: bool):
        def handler(history, session):
            session = get_session(session, workspace)
            if session.turn is None:
                yield ui(history or [], session, busy=False)
                return
            history = (history or []) + [{"role": "user", "content": "✅ Approve" if approved else "❌ Deny"}]
            session.turn.answers.put(approved)
            yield ui(history, session, busy=True)
            yield from pump(history, session)
        return handler

    def new_chat(history, session):
        session = get_session(session, workspace)
        if session.turn is not None:
            gr.Warning("Wait for the current request to finish.")
            return ui(history, session, busy=True)
        session.agent.reset()
        return ui([], session, busy=False)

    def switch_folder(path, history, session):
        session = get_session(session, workspace)
        if session.turn is not None:
            gr.Warning("Wait for the current request to finish.")
            return ui(history, session, busy=True)
        try:
            new_root = session.agent.set_workspace(path.strip())
        except ValueError as e:
            gr.Warning(str(e))
            return ui(history, session, busy=False)
        gr.Info(f"Switched to {new_root} (conversation cleared)")
        return ui([], session, busy=False)

    def refresh(history, session):
        session = get_session(session, workspace)
        return ui(history or [], session, busy=session.turn is not None,
                  asking=False)

    with gr.Blocks(title="File Agent") as demo:
        session = gr.State(None)
        gr.Markdown(f"## 🗂️ File Agent\nChat with an agent that manages files in one folder. "
                    f"Model: `{settings.provider}/{settings.model}` · Deleting, moving and overwriting always "
                    f"ask first · Deleted items go to `.trash` and can be restored.")
        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(height=560, placeholder="Ask something about the files in your folder.",
                                     buttons=["copy"])
                with gr.Row():
                    approve = gr.Button("✅ Approve", variant="primary", visible=False)
                    deny = gr.Button("❌ Deny", variant="stop", visible=False)
                box = gr.Textbox(show_label=False, autofocus=True,
                                 placeholder="Ask about your files, e.g. \"find all PDF files\"")
                gr.Examples(EXAMPLES, inputs=box, label="Try")
            with gr.Column(scale=2):
                with gr.Row():
                    folder = gr.Textbox(label="Folder", value=str(settings.workspace), scale=4)
                    switch = gr.Button("Open", scale=1)
                files = gr.Markdown()
                with gr.Row():
                    refresh_btn = gr.Button("↻ Refresh files", size="sm")
                    new_btn = gr.Button("🧹 New chat", size="sm")

        outputs = [chatbot, box, approve, deny, files, session]
        box.submit(submit, [box, chatbot, session], outputs)
        approve.click(answer(True), [chatbot, session], outputs)
        deny.click(answer(False), [chatbot, session], outputs)
        new_btn.click(new_chat, [chatbot, session], outputs)
        switch.click(switch_folder, [folder, chatbot, session], outputs)
        folder.submit(switch_folder, [folder, chatbot, session], outputs)
        refresh_btn.click(refresh, [chatbot, session], outputs)
        demo.load(refresh, [chatbot, session], outputs)
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Web UI for the file agent.")
    parser.add_argument("--workspace", help="folder the agent may access (default: ./workspace)")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true", help="don't open the browser automatically")
    opts = parser.parse_args()
    build(opts.workspace).launch(server_name="127.0.0.1", server_port=opts.port,
                                 inbrowser=not opts.no_browser, theme=gr.themes.Soft())


if __name__ == "__main__":
    main()
