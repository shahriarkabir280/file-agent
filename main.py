"""Command-line chat for the file agent.

    python main.py                       # Ollama + llama3.1:8b, ./workspace
    python main.py --model qwen3-vl:8b-instruct
    python main.py --workspace ~/Downloads
    python main.py --provider groq --model <name>
"""

import argparse
import json
import sys

from openai import APIConnectionError, APIError, NotFoundError

from agent import Agent
from config import load_settings

DIM, CYAN, YELLOW, GREEN, RED, RESET = "\033[2m", "\033[36m", "\033[33m", "\033[32m", "\033[31m", "\033[0m"
HELP = ("Commands: /workspace <folder> (switch folder), /workspace (show current), "
        "/reset (clear conversation), /help, /exit")


def confirm(question: str) -> bool:
    try:
        answer = input(f"{YELLOW}⚠  {question}. Allow? [y/N] {RESET}").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer in ("y", "yes")


LISTING_TOOLS = {"search_files", "list_directory", "tree", "search_in_files", "read_file",
                 "find_duplicates", "delete_duplicates", "list_trash"}
MAX_SHOWN_LINES = 30


def tool_output_lines(name: str, result: str) -> list[str]:
    """What the user sees under a tool call. For listings we print the real
    results ourselves: small models often reply "found 5 files" without names."""
    lines = result.splitlines() or [""]
    if name in LISTING_TOOLS and not result.startswith("Error"):
        shown = lines[:MAX_SHOWN_LINES + 1]  # header + 30 entries
        if len(lines) > len(shown):
            shown.append(f"... and {len(lines) - len(shown)} more")
        return shown
    return lines[:1]


def show_tool(name: str, args: dict, result: str) -> None:
    arg_text = ", ".join(f"{k}={json.dumps(v)[:60]}" for k, v in args.items() if k != "content")
    color = RED if result.startswith("Error") else DIM
    print(f"{DIM}  → {name}({arg_text}){RESET}")
    for line in tool_output_lines(name, result):
        print(f"{color}    {line[:120]}{RESET}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with a file-management agent.")
    parser.add_argument("--provider", help="ollama (default), groq, gemini, openrouter")
    parser.add_argument("--model", help="model name (default for ollama: file-agent-llama3.1)")
    parser.add_argument("--workspace", help="folder the agent may access (default: ./workspace)")
    parser.add_argument("--yes", action="store_true", help="auto-approve delete/move/overwrite (careful!)")
    opts = parser.parse_args()

    settings = load_settings(opts.provider, opts.model, opts.workspace)
    agent = Agent(settings)
    approve = (lambda _: True) if opts.yes else confirm

    print(f"{CYAN}File Agent{RESET} — {settings.provider}/{settings.model}")
    print(f"Workspace: {settings.workspace}")
    print(f"{DIM}{HELP}{RESET}\n")

    while True:
        try:
            user = input(f"{GREEN}you ›{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user in ("/exit", "/quit"):
            break
        if user == "/reset":
            agent.reset()
            print(f"{DIM}Conversation cleared.{RESET}\n")
            continue
        if user == "/help":
            print(f"{DIM}{HELP}{RESET}\n")
            continue
        if user == "/workspace" or user.startswith("/workspace "):
            target = user[len("/workspace"):].strip()
            if not target:
                print(f"Workspace: {agent.settings.workspace}\n")
                continue
            try:
                new_root = agent.set_workspace(target)
                print(f"{DIM}Switched workspace to {new_root} (conversation cleared).{RESET}\n")
            except ValueError as e:
                print(f"{RED}{e}{RESET}\n")
            continue
        if user.startswith("--"):
            print(f"{YELLOW}Flags like {user.split()[0]} go on the command line when starting, e.g.\n"
                  f"  .venv/bin/python main.py {user}\n"
                  f"Inside the chat, use /workspace <folder> instead.{RESET}\n")
            continue

        try:
            reply = agent.chat(user, confirm=approve, on_tool=show_tool)
        except APIConnectionError:
            print(f"{RED}Can't reach {settings.base_url}. "
                  f"{'Is Ollama running? Start it with: ollama serve' if settings.provider == 'ollama' else ''}{RESET}\n")
            continue
        except NotFoundError:
            print(f"{RED}Model '{settings.model}' not found."
                  f"{' Create it once with: ollama create file-agent-llama3.1 -f Modelfile' if settings.provider == 'ollama' else ''}"
                  f"{RESET}\n")
            continue
        except APIError as e:
            print(f"{RED}API error: {e}{RESET}\n")
            continue
        except KeyboardInterrupt:
            print(f"\n{DIM}Interrupted.{RESET}\n")
            continue
        print(f"{CYAN}agent ›{RESET} {reply}\n")


if __name__ == "__main__":
    sys.exit(main())
