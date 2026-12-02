# File Agent

A chat agent that manages files in one folder, powered by a free local model through [Ollama](https://ollama.com).

## Setup (once)

```bash
cd ~/Projects/Agents/file_agent
ollama create file-agent-llama3.1 -f Modelfile
```

This makes a version of `llama3.1:8b` that reuses the same weights, so nothing is downloaded. It changes two things:
- **8192-token context window.** Ollama's default is 4096, but the tool definitions alone use about 2300 tokens. Past the limit, Ollama silently drops the start of the prompt, which is where the instructions are.
- **Tool definitions in the system message.** The stock template places them in the newest user message only. That means every question re-reads them (about 17 seconds), and the model stops seeing them after its first tool call. With this template, only the first question is slow and later ones take about 2–3 seconds.

Run `ollama create` again after editing the `Modelfile`.

## Run it

```bash
cd ~/Projects/Agents/file_agent
ollama serve                 # in another terminal, or open the Ollama app
.venv/bin/python main.py
```

If it's slow (15 seconds or more per request), your Mac is probably short on memory. Close the browser or other heavy apps.

### Web UI

```bash
.venv/bin/python web.py --workspace demo     # opens http://127.0.0.1:7860 in your browser
```

The page has a chat, collapsible entries showing what each tool actually did, **Approve/Deny** buttons for deletes, moves and overwrites, a file panel, and a box for switching folders. It only listens on 127.0.0.1, so other devices can't reach it. That matters because the page can delete files and has no login.

Options:

```bash
.venv/bin/python main.py --workspace ~/Downloads        # manage a different folder
.venv/bin/python main.py --model qwen3-vl:8b-instruct  # try another local model
.venv/bin/python main.py --provider groq --model <name> # free cloud API (needs GROQ_API_KEY in .env)
```

In the chat:

| Command | What it does |
|---|---|
| `/workspace ~/Downloads` | Switch to another folder (clears the conversation) |
| `/workspace` | Show the current folder |
| `/reset` | Clear the conversation |
| `/exit` | Quit |

`--flags` only work on the command line when starting, not inside the chat.

## Practice folder

```bash
.venv/bin/python make_demo.py              # creates/resets ./demo with known files, dates, sizes
.venv/bin/python main.py --workspace demo
```

## Try asking

- "What's in my workspace?" / "Show me the folder tree"
- "Find all PDF files"
- "Which file mentions budget?"
- "Create notes/ideas.md with a list of 3 project ideas"
- "In report.txt change 'draft' to 'final'"
- "Move everything in old/ into archive/"
- "Delete temp.txt"
- "Find duplicate files" / "Delete the duplicates" / "Find duplicate PDFs"

## Tools

| Group | Tools |
|---|---|
| Navigate | `list_directory`, `tree`, `get_file_info`, `search_files` |
| Read | `read_file` (with line ranges), `search_in_files` |
| Write | `create_file`, `write_file`, `append_to_file`, `edit_file` |
| Manage | `create_directory`, `copy`, `move`, `rename`, `delete` |
| Trash | `list_trash`, `restore` (puts an item back where it was deleted from) |
| Duplicates | `find_duplicates` (look only), `delete_duplicates` (asks first, sends copies to trash) |

**Duplicates** are matched by content (a SHA-256 hash), not by name, so `Resume (1).pdf` is only a duplicate if it really is the same file. Which copy is kept is decided in code: a name without "(1)" or "copy" wins, then the oldest file. Safe defaults:
- Only copies **in the same folder** are removed. Identical files in different folders are reported but left alone unless you ask for "duplicates across folders".
- Hidden and system files and code folders (`venv`, `node_modules`, `.git`, `site-packages`, `__pycache__` and similar) are never touched, because identical files there are intentional.
- Empty files and symlinks are ignored.
| Bulk | `delete_matching`, `move_matching` (same name/date/size filters as `search_files`) |

Date filters take plain phrases and are worked out in code, never by the model: `before 2026-05-01`, `after 2026-05-01`, `since 2026-05-01`, `2026-11-01 to 2026-11-15`, `today`, `this week`, `this month`, `last month`, `last 7 days`, `older than 6 months`. Add "created" to your request to filter by creation date instead of modified date.

## Safety

- **Sandboxed:** the agent can only access the workspace folder (`./workspace` by default). Paths like `../` and symlinks pointing outside are rejected.
- **Asks first** before delete, move, or overwriting an existing file (skip with `--yes`).
- **Delete = trash:** deleted items go to `workspace/.trash/`, and "restore X" puts them back where they were.
- **Short memory on purpose:** only the last 4 questions are kept. Older file lists and filters would otherwise leak into new questions.
- **Unknown arguments are errors:** if the model invents an argument name, the call fails. A filter is never silently ignored, so it can't widen a bulk delete.
- **Loop guard:** stops the model from repeating the same call endlessly.
- **Context budget:** old tool results are dropped before the conversation outgrows the model's context window.

## Tests

```bash
.venv/bin/python tests/test_tools.py        # every tool + sandbox, no model needed (~1s)
.venv/bin/python tests/test_agent_loop.py   # agent loop with a scripted fake model (~1s)
.venv/bin/python tests/test_web.py          # web UI logic: live tool updates, approve/deny, errors (~3s)
.venv/bin/python tests/e2e_agent.py         # real requests through Ollama, checks files on disk (~2-3 min)
.venv/bin/python tests/e2e_session.py       # one long 23-step conversation on the demo folder (~3 min)
.venv/bin/python tests/e2e_agent.py --runs 3 --only bulk   # repeat a subset to measure reliability
```

## Files

| File | Purpose |
|---|---|
| `tools.py` | File operations, sandboxing, tool schemas |
| `agent.py` | Model ↔ tools loop (no terminal I/O, so a web UI can reuse it) |
| `config.py` | Provider / model / workspace settings |
| `main.py` | Command-line chat |
| `web.py` | Web UI (Gradio) |
| `Modelfile` | Ollama model with a larger context window |
| `tests/` | Tool, loop, and end-to-end tests |
