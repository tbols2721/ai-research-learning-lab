"""Week 1 to 10 checks. Run python3 check.py 1 or python3 check.py 1 --reference."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import math
from pathlib import Path
import runpy
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from timeit import repeat
import traceback
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parent
FIXTURE = ROOT / "work" / "runs.csv"
OUT = "run,mean_loss\nalpha,1.250000\nbeta,2.000000\ndelta,1.500000\n"
FIRST = ("hours", "count_at_least", "mse", "test_mse", "linear",
         "read_runs", "repeated_counts", "summary", "dot", "matmul")


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def matches(actual, expected):
    if isinstance(expected, (list, tuple)):
        return (type(actual) is type(expected) and len(actual) == len(expected)
                and all(matches(x, y) for x, y in zip(actual, expected)))
    if isinstance(expected, (int, float)):
        return (type(actual) in (int, float)
                and math.isclose(actual, expected, rel_tol=0, abs_tol=1e-10))
    return actual == expected


def check(fn, args, expected):
    actual = fn(*args)
    require(matches(actual, expected),
            f"{fn.__name__}{args!r} returned {actual!r}. Expected {expected!r}.")


def invalid(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError(f"{fn.__name__}{args!r} should raise ValueError.")


def challenge_tests(m):
    m.test_mse(m.mse)

    def mutant(a, b):
        if not a and not b and fault == "empty lists":
            return 0.0
        if len(a) != len(b) and fault == "unequal lists":
            return 0.0
        result = m.mse(a, b)
        if result == 0 and fault == "perfect predictions":
            return 0.1
        if fault == "a wrong denominator":
            return result * len(a)
        return result

    for fault in ["perfect predictions", "a wrong denominator", "empty lists", "unequal lists"]:
        try:
            m.test_mse(mutant)
        except AssertionError:
            continue
        raise AssertionError(f"Your tests missed a bug involving {fault}. Add a check for it.")


def time_counts(m):
    for tokens, expected in [([], {}), (["ML", "ml", "ML"], {"ML": 2, "ml": 1}),
                             (["a", "b", "a", "c", "b"], {"a": 2, "b": 2, "c": 1})]:
        for fn in [m.repeated_counts, m.one_pass_counts]:
            check(fn, (tokens[:],), expected)
    print("Median time in milliseconds over 5 trials per size")
    print("Tokens      Repeated     One pass")
    for n in (250, 500, 1000):
        tokens = [str(i % 23) for i in range(n)]
        expected = {str(i): tokens.count(str(i)) for i in range(23)}
        times = []
        for fn in [m.repeated_counts, m.one_pass_counts]:
            require(fn(tokens[:]) == expected, f"Check {fn.__name__} on {n} tokens.")
            times.append(1000 * statistics.median(repeat(lambda: fn(tokens), number=1, repeat=5)))
        print(f"{n:6} {times[0]:13.4f} {times[1]:12.4f}")


def check_cli(m, script):
    check(m.summary, ({"b": [2., 3.], "a": [0.]},), "run,mean_loss\na,0.000000\nb,2.500000\n")
    check(m.summary, ({"a,b": [0.]},), 'run,mean_loss\n"a,b",0.000000\n')
    check(m.summary, ({},), "run,mean_loss\n")
    with TemporaryDirectory() as directory:
        def run(*args):
            return subprocess.run([sys.executable, "-B", str(script), *args], cwd=directory,
                                  capture_output=True, timeout=10)
        first, second = run(str(FIXTURE)), run(str(FIXTURE))
        require(first.returncode == 0, "Command failed. Check main(args).\n" + first.stderr.decode())
        require((first.stdout, first.stderr, first.returncode) ==
                (second.stdout, second.stderr, second.returncode), "Two executions produced different results.")
        require(first.stdout == OUT.encode(), "Check row order, decimal places and line endings. Expected\n" + OUT)
        require(first.stderr.strip() == b"Rejected rows: 6", "Write 'Rejected rows: 6' to standard error.")
        Path(directory, "bad.csv").write_text("x,y\n", encoding="utf-8")
        for args in [[], ["missing.csv"], ["bad.csv"]]:
            r = run(*args)
            require(r.returncode == 2 and r.stderr.strip() and not r.stdout and b"Traceback" not in r.stderr,
                    f"With arguments {args}, print a clear error on stderr and exit 2.")
            if args:
                require(args[0].encode() in r.stderr, "Include the file name in your error.")


def assess(week, m, script):
    if week == 1:
        check(m.hours, (3, 25), 1.25)
        check(m.hours, (0, 10), 0.)
        check(m.hours, (2, 45), 1.5)
        check(m.squared_error, (2, 5), 9)
        check(m.squared_error, (4, 4), 0)
        check(m.squared_error, (-0.5, -2), 2.25)
    elif week == 2:
        check(m.count_at_least, ([1, 2, 3, 2], 2), 3)
        check(m.count_at_least, ([], 3), 0)
        check(m.mean, ([2, 3],), 2.5)
        check(m.mean, ([-6],), -6)
        invalid(m.mean, [])
    elif week in (3, 4):
        check(m.mse, ([1, 4], [2, 2]), 2.5)
        check(m.mse, ([2, 3], [2, 3]), 0)
        check(m.mse, ([-2, 1, 3], [1, 1, 1]), 13 / 3)
        invalid(m.mse, [], [])
        invalid(m.mse, [1], [2, 3])
        invalid(m.mse, [1, 2], [3])
        if week == 4:
            challenge_tests(m)
    elif week == 5:
        for x, w, b in [(-2, 3, -1), (0, -2, 1), (1.5, 0.25, -3)]:
            check(m.linear, (x, w, b), w*x+b)
            check(m.inverse, (w*x+b, w, b), x)
        invalid(m.inverse, 5, 0, 5)
        check(m.exponent_table, ([0, 3, 10],), [(0, 1, 0.), (3, 8, 3.), (10, 1024, 10.)])
    elif week == 6:
        check(m.read_runs, (FIXTURE,), ({"beta": [3., 1.], "alpha": [2.5, 0.], "delta": [1.5]},
                                      [5, 7, 8, 9, 10, 11]))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "new.csv"
            path.write_text('run,step,loss\n"m,n",0,0\nx,-1,1\nz,3,-inf\n x ,1,2\nq,2\n', encoding="utf-8")
            check(m.read_runs, (path,), ({"m,n": [0.], "x": [2.]}, [3, 4, 6]))
            for bad in ["run,value\n", ""]:
                path.write_text(bad, encoding="utf-8")
                invalid(m.read_runs, path)
    elif week == 7:
        time_counts(m)
    elif week == 8:
        check_cli(m, script)
    elif week == 9:
        check(m.dot, ([1, 2], [3, 4]), 11)
        check(m.dot, ([-2, 1], [1, 2]), 0)
        invalid(m.dot, [], [])
        invalid(m.dot, [2], [1, 2])
        check(m.norm, ([3, 4],), 5.)
        check(m.norm, ([0, 0],), 0.)
        check(m.cosine, ([2, 2], [5, 5]), 1.)
        check(m.cosine, ([1, 0], [1, 1]), 1 / math.sqrt(2))
        invalid(m.cosine, [0, 0], [1, 2])
        invalid(m.cosine, [1, 2], [0, 0])
        check(m.rank_vectors, ([1, 0], [[-1, 0], [1, 1], [1, 0], [2, 0]]), [2, 3, 1, 0])
    elif week == 10:
        a, b = [[1, 2, 3], [4, 5, 6]], [[1, 2], [3, 4], [5, 6]]
        check(m.matmul, (a, b), [[22, 28], [49, 64]])
        check(m.matmul, ([[0.1, 0.2]], [[3], [4]]), [[1.1]])
        check(m.matmul, ([[1, 0], [0, 1]], a), [[1, 2, 3], [4, 5, 6]])
        for x, y in [(a, a), ([], b), ([[]], []), ([[1], [1, 2]], [[1]]),
                     ([[1, 2]], [[1], [2, 3]]), ([[1]], [[]])]:
            invalid(m.matmul, x, y)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("week", type=int, choices=range(1, 11))
    parser.add_argument("--reference", action="store_true", help="Check the worked solutions.")
    args = parser.parse_args(argv)
    week = args.week
    source = "solutions" if args.reference else "work"
    script = ROOT / source / "foundations.py"
    print(f"Week {week}   Checking {source}/foundations.py", flush=True)
    if not __debug__:
        print("Please run Python without -O. These exercises need assertions.")
        return 2
    try:
        output = StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            module = SimpleNamespace(**runpy.run_path(str(script)))
        require(not output.getvalue(), "Keep commands and print calls inside functions or the main guard.")
        assess(week, module, script)
    except NotImplementedError as exc:
        print(f"Next step: Open {source}/foundations.py and find def {str(exc) or FIRST[week-1]}.")
        print("Read its instructions. Replace the entire raise NotImplementedError line with your code.")
        print(f"Save the file. Run python3 check.py {week} again. See guides/foundations.md for help.")
        return 1
    except (Exception, SystemExit) as exc:
        lines = [f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename == str(script)]
        if isinstance(exc, SyntaxError):
            lines.append(exc.lineno)
        if lines:
            print(f"Inspect line {lines[-1]} in {source}/foundations.py.")
        print(f"{type(exc).__name__}: {str(exc) or 'A test failed. Check the expected value.'}")
        print("Work through one example on paper, change one thing and run the check again.")
        return 1
    print("PASS    Automated checks complete. Finish the independent exercise in guides/foundations.md.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
