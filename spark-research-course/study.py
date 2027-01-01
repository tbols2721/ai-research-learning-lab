"""Offline, one-week-at-a-time study guide. Only --done, --undo and d/u save progress."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import textwrap

ROOT = Path(__file__).resolve().parent
COURSE = json.loads((ROOT / "curriculum.json").read_text(encoding="utf-8"))
LOG = ROOT / "work" / "progress.json"
done = set(json.loads(LOG.read_text()) if LOG.exists() else [])


def mark(n, finished):
    if finished:
        done.add(n)
    else:
        done.discard(n)
    tmp = LOG.with_suffix(".tmp")
    tmp.write_text(json.dumps(sorted(done)) + "\n")
    tmp.replace(LOG)


def current():
    return next((n for n in range(1, 73) if n not in done), 72)


def week_lines(n, width, practice=False):
    m = COURSE[(n - 1) // 4]
    w = m["weeks"][(n - 1) % 4]
    if practice:
        part = m["practice"]
        lines = textwrap.wrap(f"Lab {m['module']:02d}   {part['title']}", width)
        for label,body in [("Predict",part["prompt"]), ("Math",part["math"]),
                           ("Explain",part["why"]), ("Fault",part["bug"]),
                           ("Extend",part["harder"]), ("Save",part["save"]),
                           ("Oral",part["oral"]), ("Guide",part["guide"]), ("Run","|".join(part["cmd"]))]:
            for j, row in enumerate(body.split("|")):
                lines.extend(textwrap.wrap((label if j==0 else "").ljust(8)+row,
                             width, subsequent_indent=" "*8))
        return lines
    title = f"Week {n:02d} / 72   {w['title']}   {'[done]' if n in done else ''}"
    lines = textwrap.wrap(title, width)
    for label, body in [("Learn", w["learn"]), ("Build", w["build"]), ("Check", w["verify"]),
                         ("AI", m["ai"]), ("Read", m["read"]),
                         ("Guide", m["lab"]), ("Start", (w["check_cmd"]+"  |  "+w["starter"]) if "starter" in w else m["practice"]["cmd"][0])]:
        lines.extend(textwrap.wrap(label.ljust(8) + body, width, subsequent_indent=" " * 8))
    lines.append(f"Lab     python3 study.py {n} --lab")
    if n % 4 == 0:
        lines.extend(textwrap.wrap("Pass    " + m["pass"], width, subsequent_indent=" " * 8))
    return lines


def browse(n):
    color = "" if "NO_COLOR" in os.environ else "\033[92;40m"
    reset = "\033[0m" if color else ""
    page = 0
    practice = False
    try:
        while True:
            width, height = shutil.get_terminal_size()
            lines = week_lines(n, max(25, min(width - 2, 100)), practice)
            size = max(3, height - 5)
            pages = [lines[i:i+size] for i in range(0, len(lines), size)]
            page = min(page, len(pages) - 1)
            print(color + "\033[2J\033[H", end="")
            print("\n".join(pages[page]))
            print(f"\nPage {page+1}/{len(pages)}   {len(done)}/72 done")
            cmd = input("Enter next | p back | l lab/week | d done | u undo | # week | q quit > ").lower().strip()
            if cmd == "q":
                break
            if cmd == "l":
                practice, page = not practice, 0
            elif cmd in ("d", "u"):
                mark(n, cmd == "d")
            elif cmd == "p":
                if page:
                    page -= 1
                else:
                    n, page = max(n - (4 if practice else 1), 1), 0
            elif cmd in ("", "n"):
                if page + 1 < len(pages):
                    page += 1
                else:
                    n, page = min(72, n + (4 if practice else 1)), 0
            elif cmd.isdigit() and 1 <= int(cmd) <= 72:
                n, page = int(cmd), 0
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        print(reset)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("week", type=int, nargs="?", help="1 through 72, defaults to first unfinished")
    a = p.add_mutually_exclusive_group()
    a.add_argument("--read", action="store_true", help="Open the terminal reader")
    a.add_argument("--done", action="store_true", help="Record the specified week as complete")
    a.add_argument("--undo", action="store_true", help="Reopen the specified week")
    a.add_argument("--lab", action="store_true", help="Show the full module exercise")
    a.add_argument("--map", action="store_true", help="Show all modules")
    args = p.parse_args()
    if args.week is not None and not 1 <= args.week <= 72:
        p.error("Choose a week from 1 to 72.")
    if args.map:
        for i, m in enumerate(COURSE):
            start = 4*i+1
            count = len(done.intersection(range(start, start+4)))
            print(f"{start:02d}-{start+3:02d}  {count}/4  {m['title']}")
        return
    n = args.week or current()
    if args.done or args.undo:
        if args.week is None:
            p.error("State the week number to change progress.")
        mark(n, args.done)
        print(f"Week {n} updated. {len(done)}/72 complete.")
    elif args.read and sys.stdin.isatty() and sys.stdout.isatty():
        browse(n)
    else:
        print("\n".join(week_lines(n, 86, args.lab)))


if __name__ == "__main__":
    main()
