#!/usr/bin/env python3
"""Vault and approval gate. Standard library only."""
import argparse
import datetime
import fnmatch
import hashlib
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VAULT = ROOT / "vault"
MODULES = VAULT / "modules"
PLANS = VAULT / "plans"

# Writable without any approval.
ALWAYS = ["vault/plans/*", "vault/logs/*", "vault/decisions/*", "vault/state/*", "vault/learn/*"]
# Writable inside any approved module.
SHARED = ["pyproject.toml", ".env.example", ".gitignore", "README.md", "docs/*"]


def now() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M")


def owner() -> str:
    f = ROOT / ".owner"
    if not f.exists():
        sys.exit("Create a .owner file containing A, B or C.")
    return f.read_text(encoding="utf-8-sig").strip().upper()


def load(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    m = re.match(r"---\n(.*?)\n---\n", text.replace("\r\n", "\n"), re.S)
    if not m:
        sys.exit(f"{path.name}: missing frontmatter")
    meta = {}
    for line in m.group(1).split("\n"):
        key, _, val = line.partition(":")
        val = val.strip()
        if val.startswith("[") and val.endswith("]"):
            val = [v.strip().strip("\"'") for v in val[1:-1].split(",") if v.strip()]
        meta[key.strip()] = val.strip('"') if isinstance(val, str) else val
    meta["_path"] = path
    return meta


def modules() -> dict:
    return {p.stem: load(p) for p in MODULES.glob("*.md")}


def get(mid: str) -> dict:
    mods = modules()
    if mid.upper() not in mods:
        sys.exit(f"Unknown module {mid}")
    return mods[mid.upper()]


def set_meta(mod: dict, **changes) -> None:
    path = mod["_path"]
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    head, body = text[4:].split("\n---\n", 1)
    lines = head.split("\n")
    for key, val in changes.items():
        new = f"{key}: {val}".rstrip()
        for i, line in enumerate(lines):
            if line.split(":")[0].strip() == key:
                lines[i] = new
                break
        else:
            lines.append(new)
    path.write_text("---\n" + "\n".join(lines) + "\n---\n" + body, encoding="utf-8", newline="\n")


def plan_hash(mid: str) -> str:
    data = (PLANS / f"{mid}.md").read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()[:12]


def plan_unchanged(mod: dict) -> bool:
    return (PLANS / f"{mod['id']}.md").exists() and mod.get("plan_hash") == plan_hash(mod["id"])


def matches(rel: str, patterns) -> bool:
    return any(fnmatch.fnmatchcase(rel, p) for p in patterns)


def allowed_paths(mod: dict):
    return ALWAYS + SHARED + list(mod.get("paths", []))


def history(mid: str, text: str) -> None:
    f = VAULT / "logs" / f"approvals-{mid}.md"
    f.parent.mkdir(parents=True, exist_ok=True)
    with f.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(f"- {now()} [[{mid}]] {text}\n")


def confirm(mid: str) -> str:
    if not sys.stdin.isatty():
        sys.exit("This command is for a human in an interactive terminal.")
    if input(f"Type {mid} to confirm: ").strip().upper() != mid:
        sys.exit("Cancelled.")
    return owner()


def deps_missing(mod: dict, mods: dict):
    return [d for d in mod.get("depends_on", []) if mods[d]["status"] != "done"]


def cmd_planned(a):
    m = get(a.id)
    if m["status"] not in ("todo", "planned", "approved"):
        sys.exit(f"{m['id']} is {m['status']}; cannot mark it planned.")
    if not (PLANS / f"{m['id']}.md").exists():
        sys.exit("Write the plan file first.")
    set_meta(m, status="planned", plan_hash="", approved_by="")
    print(f"{m['id']} is waiting for human approval.")


def cmd_approve(a):
    m, mods = get(a.id), modules()
    mid = m["id"]
    if m["status"] != "planned":
        sys.exit(f"{mid} is {m['status']}, not planned.")
    missing = deps_missing(m, mods)
    if missing:
        sys.exit(f"Dependencies not done: {', '.join(missing)}. Merged already? Pull main first.")
    busy = [x for x, v in mods.items()
            if v["owner"] == m["owner"] and v["status"] in ("approved", "review") and x != mid]
    if busy:
        sys.exit(f"Finish {', '.join(busy)} first. One module at a time.")
    who = confirm(mid)
    set_meta(m, status="approved", plan_hash=plan_hash(mid), approved_by=f"{who} {now()}")
    history(mid, f"plan approved by {who} (plan {plan_hash(mid)})")
    print(f"{mid} approved. Tell Antigravity: /h-build {mid}")


def cmd_reject(a):
    m = get(a.id)
    if m["status"] not in ("planned", "approved", "review"):
        sys.exit(f"Nothing to reject: {m['id']} is {m['status']}.")
    who = confirm(m["id"])
    set_meta(m, status="planned", plan_hash="", approved_by="")
    history(m["id"], f"rejected by {who}: {a.reason}")


def cmd_review(a):
    m = get(a.id)
    if m["status"] != "approved" or not plan_unchanged(m):
        sys.exit("Needs status approved and an unchanged plan.")
    set_meta(m, status="review")
    print(f"{m['id']} is waiting for review. Halt here.")


def cmd_accept(a):
    m = get(a.id)
    if m["status"] != "review":
        sys.exit(f"{m['id']} is {m['status']}, not in review.")
    who = confirm(m["id"])
    set_meta(m, status="done")
    history(m["id"], f"accepted by {who}")
    mid = m["id"]
    print(f"Done. Commit this, push, squash-merge the PR, then on main:\n"
          f"  git pull && git tag mod/{mid} && git push origin mod/{mid}")


def cmd_reopen(a):
    m = get(a.id)
    who = confirm(m["id"])
    set_meta(m, status="todo", plan_hash="", approved_by="")
    history(m["id"], f"reopened by {who}: {a.reason}")


def cmd_status(a):
    for mid, m in sorted(modules().items(), key=lambda kv: (kv[1]["phase"], kv[1]["owner"], int(kv[0][1:]))):
        flag = ""
        if m["status"] == "approved" and not plan_unchanged(m):
            flag = "  PLAN CHANGED, needs approval again"
        print(f"P{m['phase']} {mid:<4} {m['owner']}  {m['status']:<9} {m['title']}{flag}")


def cmd_next(a):
    who, mods = owner(), modules()
    mine = sorted((m for m in mods.values() if m["owner"] == who and m["status"] != "done"),
                  key=lambda m: int(m["id"][1:]))
    active = [m for m in mine if m["status"] != "todo"]
    ready = active or [m for m in mine if not deps_missing(m, mods)]
    if ready:
        m = ready[0]
        print(f"Next: {m['id']} ({m['status']}) {m['title']}")
    elif mine:
        m = mine[0]
        print(f"Blocked: {m['id']} waits for {', '.join(deps_missing(m, mods))}. "
              "Offer to review a teammate's pull request.")
    else:
        print("All your modules are done.")


def cmd_dependents(a):
    target, mods = get(a.id)["id"], modules()
    found, frontier = set(), {target}
    while frontier:
        frontier = {x for x, m in mods.items() if set(m.get("depends_on", [])) & frontier} - found
        found |= frontier
    for x in sorted(found):
        print(x, mods[x]["status"], mods[x]["title"])


def cmd_board(a):
    mods = modules()
    out = ["# Board (generated, do not edit)", ""]
    for status in ("review", "approved", "planned", "todo", "done"):
        out.append(f"## {status}")
        out += [f"- [[{x}]] ({m['owner']}) {m['title']}"
                for x, m in sorted(mods.items()) if m["status"] == status]
        out.append("")
    (VAULT / "Board.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
    print("Wrote vault/Board.md")


def git(*args) -> list:
    r = subprocess.run(["git", "-c", "core.quotepath=false", *args], cwd=ROOT,
                       capture_output=True, text=True, encoding="utf-8")
    if r.returncode:
        sys.exit(r.stderr.strip())
    return [x for x in r.stdout.split("\n") if x]


def changed_files(base: str) -> set:
    start = git("merge-base", base, "HEAD")[0]
    return (set(git("diff", "--name-only", "--no-renames", start))
            | set(git("ls-files", "--others", "--exclude-standard")))


def scope_check(mod: dict, base: str) -> bool:
    ok = True
    if mod["status"] not in ("approved", "review", "done"):
        print(f"FAIL {mod['id']} is {mod['status']}: code without an approved plan")
        ok = False
    elif not plan_unchanged(mod):
        print("FAIL plan changed after approval")
        ok = False
    for f in sorted(changed_files(base)):
        if not (matches(f, allowed_paths(mod)) or f.startswith("vault/modules/")):
            print(f"FAIL outside module scope: {f}")
            ok = False
    return ok


def base_ref() -> str:
    r = subprocess.run(["git", "rev-parse", "--verify", "-q", "origin/main"], cwd=ROOT, capture_output=True)
    return "origin/main" if r.returncode == 0 else "main"


def cmd_check(a):
    branch = a.branch or git("rev-parse", "--abbrev-ref", "HEAD")[0]
    if branch.startswith("chore/"):
        print("chore branch: module scope not checked, review by hand")
        return
    found = re.match(r"mod/(M\d+)\b", branch)
    if not found:
        sys.exit("Branch must be mod/<ID>-name or chore/name")
    if not scope_check(get(found.group(1)), a.base or base_ref()):
        sys.exit(1)
    print("Scope check passed.")


def cmd_verify(a):
    ok = scope_check(get(a.id), base_ref())
    for cmd in ([sys.executable, "-m", "ruff", "check", ".", "--extend-exclude", "scripts"], [sys.executable, "-m", "pytest", "-q"]):
        print("$", " ".join(cmd[1:]), flush=True)
        code = subprocess.run(cmd, cwd=ROOT).returncode
        if code and not (cmd[2] == "pytest" and code == 5):  # 5 = no tests collected
            ok = False
    print("VERIFY PASSED" if ok else "VERIFY FAILED")
    sys.exit(0 if ok else 1)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(required=True)
    for name, fn, extra in [
        ("status", cmd_status, ()), ("next", cmd_next, ()), ("board", cmd_board, ()),
        ("planned", cmd_planned, ("id",)), ("approve", cmd_approve, ("id",)),
        ("review", cmd_review, ("id",)), ("accept", cmd_accept, ("id",)),
        ("reject", cmd_reject, ("id", "reason")), ("reopen", cmd_reopen, ("id", "reason")),
        ("dependents", cmd_dependents, ("id",)), ("verify", cmd_verify, ("id",)),
    ]:
        s = sub.add_parser(name)
        for arg in extra:
            s.add_argument(arg)
        s.set_defaults(fn=fn)
    s = sub.add_parser("check")
    s.add_argument("--branch")
    s.add_argument("--base")
    s.set_defaults(fn=cmd_check)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
