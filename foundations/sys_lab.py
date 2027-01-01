"""Find log lines that contain one search term.

Try this in Bash
    printf 'INFO ready\\nERROR timeout\\n' | python3 sys_lab.py ERROR
    echo $?

For keyboard input, run python3 sys_lab.py ERROR, type some lines,
then press Ctrl+D on an empty line to finish.

Practice
    1. Match "error" and "ERROR" with the same search term.
    2. Add line numbers with enumerate(sys.stdin, start=1).
    3. Return status 1 if no lines match. Keep 2 for usage errors.
"""

import sys


def main():
    # argv[0] holds the script name. We need one more item.
    if len(sys.argv) != 2:
        print('Usage: python3 sys_lab.py "search term"', file=sys.stderr)
        return 2

    term = sys.argv[1]
    count = 0

    # Read one line at a time, even for a large log file.
    for line in sys.stdin:
        if term in line:
            # The input line usually includes its own newline.
            print(line, end="")
            count += 1

    # Keep the summary separate from the matching lines.
    print(f"Matches: {count}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
