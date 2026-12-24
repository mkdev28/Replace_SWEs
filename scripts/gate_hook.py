#!/usr/bin/env python3
"""Antigravity PreToolUse hook: blocks writes without an approved plan.

Antigravity ignores a hook that crashes, so every error here becomes a deny.
This is a guardrail, not a security boundary: a shell command can still write
files. `vault.py verify` and the CI check catch that from the git diff.
"""
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

WRITE_TOOLS = {"write_to_file", "replace_file_content", "multi_replace_file_content",
               "write_file", "edit_file"}
PATH_KEYS = {"targetfile", "target_file", "path", "filepath", "file_path", "absolutepath"}
BLOCKED_COMMANDS = [
    (r"vault\.py[\"']?\s+(approve|accept|reject|reopen)\b", "Only the human runs this, in their own terminal."),
    (r"git\s+push\b.*(\s--force\b|\s-f\b|\s--force-with-lease\b)", "No force push."),
    (r"git\s+reset\s+.*--hard", "No hard reset. Use git revert."),
    (r"--no-verify", "Do not skip checks."),
    (r"git\s+(merge|tag)\b(?!-)", "Merging and tagging are done by the human."),
    (r"(>|\btee\b|sed\s+-i|Set-Content|Out-File|\brm\b|\bmv\b|\bcp\b|\bdel\b).*"
     r"(vault[\\/](modules|spec)|scripts[\\/]|\.agents[\\/]|\.owner)", "Protected path."),
]


def decide(call: dict, payload: dict):
    name = call.get("name", "")
    args = call.get("args") or {}
    values = {k.lower(): v.strip().strip('"') for k, v in args.items() if isinstance(v, str)}

    if name == "run_command":
        cmd = values.get("commandline") or values.get("command")
        if not cmd:
            return "deny", f"Gate could not read the command. Argument keys: {list(args)}"
        for pattern, why in BLOCKED_COMMANDS:
            if re.search(pattern, cmd, re.I):
                return "deny", why
        return "allow", ""

    if name not in WRITE_TOOLS and "targetfile" not in values:
        return "allow", ""

    import vault

    target = next((v for k, v in values.items() if k in PATH_KEYS), None)
    if not target:
        return "deny", f"Gate could not find the file path. Argument keys: {list(args)}"
    path = Path(target)
    if not path.is_absolute():
        path = vault.ROOT / path
    path = path.resolve()
    rel = os.path.relpath(os.path.normcase(path), os.path.normcase(vault.ROOT)) \
        if path.drive == vault.ROOT.drive else ".."
    if rel == ".." or rel.startswith(".." + os.sep):
        # Antigravity's own artifacts (plans, task lists) live outside the repo.
        own = [payload.get("artifactDirectoryPath"), str(Path.home() / ".gemini")]
        for base in filter(None, own):
            if path.is_relative_to(Path(base).expanduser().resolve()):
                return "allow", ""
        return "deny", "Writing outside the repository."
    rel = path.relative_to(vault.ROOT).as_posix()

    if path.name == ".env":
        return "deny", "The human manages .env."
    if vault.matches(rel, vault.ALWAYS):
        if rel.startswith("vault/state/") and rel != f"vault/state/{vault.owner()}.md":
            return "deny", "That is a teammate's state file."
        if rel.startswith("vault/logs/approvals"):
            return "deny", "The approval log is written only by vault.py."
        return "allow", ""
    mine = [m for m in vault.modules().values()
            if m["owner"] == vault.owner() and m["status"] == "approved"]
    if not mine:
        return "deny", "No approved module. Write the plan (/h-plan), then wait for the human to approve."
    for mod in mine:
        if not vault.plan_unchanged(mod):
            return "deny", f"Plan for {mod['id']} changed after approval. It needs approval again."
        if vault.matches(rel, vault.allowed_paths(mod)):
            return "allow", ""
    return "force_ask", f"{rel} is outside the scope of {', '.join(m['id'] for m in mine)}. Allow only to override."


def main():
    try:
        payload = json.load(sys.stdin)
        decision, reason = decide(payload.get("toolCall") or {}, payload)
    except BaseException as exc:  # includes SystemExit from vault.py
        decision, reason = "deny", f"Gate error: {exc}"
    print(json.dumps({"decision": decision, "reason": reason}))


if __name__ == "__main__":
    main()
