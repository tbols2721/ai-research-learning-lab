"""Run from the course root with python3 addons/language/check.py [week] [--demo]."""

import argparse
import math
import random


def equal(got, want, label):
    if got != want:
        raise AssertionError(f"{label}: expected {want!r}, got {got!r}")


def close(got, want, label):
    if not math.isclose(got, want, abs_tol=1e-9, rel_tol=1e-8):
        raise AssertionError(f"{label}: expected {want:.9g}, got {got!r}")


def rejects(exc, func, *args):
    try:
        func(*args)
    except exc:
        return
    raise AssertionError(f"{func.__name__}{args!r} should raise {exc.__name__}")


def bytes_check(m):
    equal(m.encode("é"), [195, 169], "one character, two bytes")
    for text in ("", "one  two\n", "λ雪", "🚀", "e\u0301"):
        equal(m.decode(m.encode(text)), text, "round trip")
    rejects(UnicodeDecodeError, m.decode, [195])
    return f"é -> {m.encode('é')}. A single leading byte is incomplete."


def merge_check(m):
    ids = [65] * 5
    result = m.merge(ids, (65, 65), 256)
    equal(result, [256, 256, 65], "overlap")
    equal(ids, [65] * 5, "preserve input")
    equal(m.merge([1, 2, 2, 3, 2], (2, 3), 9), [1, 2, 9, 2], "scan order")
    equal(m.learn_merges(["a", "b"], 5), [], "document boundaries")
    equal(m.learn_merges(["bc", "ab"], 1), [(97, 98)], "tie break")
    rules = m.learn_merges(["abab", "ac"], 3)
    equal(rules, [(97, 98), (97, 99), (256, 256)], "frequency then tie")
    return f"AAAAA -> {result}. The last A remains."


def split_check(m):
    rows = [("A", "red"), ("B", "blue"), ("A", "red fox"), ("C", "green")]
    parts = m.split(rows.copy(), {"B"}, {"C"})
    equal(parts, {"train": [rows[0], rows[2]], "valid": [rows[1]], "test": [rows[3]]},
          "family assignment")
    rejects(ValueError, m.split, rows, {"C"}, {"C"})
    rejects(ValueError, m.split, rows + [("B", "  red\tfox")], {"B"}, {"C"})
    return "A stays together in train. A whitespace copy in validation was caught."


def next_check(m):
    equal(m.shift([4, 8, 2]), ([4, 8], [8, 2]), "target shift")
    equal(m.shift([4]), ([], []), "short input")
    train = [[0, 1, 0, 1], [1, 1]]
    held = [[0, 1, 1], [0, 1]]
    loss = m.bigram_nll(train, held, 2)
    close(loss, -(2 * math.log(0.75) + math.log(0.5)) / 3, "weight by pair count")
    close(m.bigram_nll([[0, 1], [0, 1]], [[1, 0]], 2), math.log(2), "unseen context")
    close(m.bigram_nll([], [[2, 1]], 3), math.log(3), "empty training set")
    rejects(ValueError, m.bigram_nll, train, [[0], [1]], 2)
    return f"Bigram loss {loss:.6f} nats per pair. Uniform loss {math.log(2):.6f}."


def score_check(m):
    equal(m.score("copy", "ABA", "ABA"), (True, 1.0), "exact")
    equal(m.score("reverse", "AAB", "BAA"), (True, 1.0), "reversal")
    equal(m.score("reverse", "AB", "B"), (False, 0.5), "missing symbol")
    equal(m.score("copy", "AA", ""), (False, 0.0), "empty answer")
    equal(m.score("copy", "AAA", "AAB"), (False, 2 / 3), "one error")
    exact, fraction = m.score("reverse", "AB", "BA!")
    equal((exact, fraction), (False, 1.0), "extra symbol")
    rejects(ValueError, m.score, "sort", "AC", "AC")
    return f"Reverse AB. Answer BA! earns partial credit {fraction:.0%}, exact match {exact}."


def supervised_check(m):
    # Prompt [0, 1], answer [2, 1], padding [0]. Row 1 predicts token 2.
    tokens = [0, 1, 2, 1, 0]
    rows = [[0, 0, 0], [0, 0, math.log(2)], [0, 0, 0], [0, 0, 0]]
    loss = m.response_nll(rows, tokens, 2, 4)
    close(loss, (math.log(2) + math.log(3)) / 2, "only two answer targets")
    rows[0] = [1e4, -1e4, 0]
    rows[3] = [-1e4, 1e4, 0]
    close(m.response_nll(rows, tokens, 2, 4), loss, "ignored rows")
    close(m.response_nll([[1e4, -1e4]], [0, 1], 1, 2), 2e4, "large logits")
    rejects(ValueError, m.response_nll, rows, tokens, 2, 2)
    rejects(ValueError, m.response_nll, rows[:-1], tokens, 2, 4)
    return f"Two answers. Loss stays {loss:.6f} after changing prompt and pad predictions."


def preference_check(m):
    ref = [math.log(0.6), math.log(0.4)]
    saved = ref.copy()
    start, grad = m.preference(ref.copy(), ref, 0.2)
    close(start, math.log(2), "identical distributions")
    close(grad, -0.1, "sign and scale")
    # Represent two possible answers with one unconstrained log-odds parameter.
    def loss_grad(margin):
        offset = math.log1p(math.exp(margin))
        return m.preference([margin - offset, -offset], ref, 0.2)
    x = math.log(1.5)
    end, _ = loss_grad(x - grad)
    equal(end < start, True, "single gradient step")
    h, x = 1e-5, -0.7
    finite_diff = (loss_grad(x + h)[0] - loss_grad(x - h)[0]) / (2 * h)
    close(loss_grad(x)[1], finite_diff, "derivative away from zero")
    equal(ref, saved, "frozen reference")
    for logits, want, slope in [([-2000, 0], 2000, -1), ([0, -2000], 0, 0)]:
        actual, g = m.preference(logits, [-math.log(2)] * 2, 1)
        close(actual, want, "extreme loss")
        close(g, slope, "extreme derivative")
    rejects(ValueError, m.preference, saved, ref, 0)
    return f"One margin update at rate 1 changes loss from {start:.6f} to {end:.6f}."


def bandit_check(m):
    counts, means = m.bandit([(0, 1), (1, 1), (1, 1), (1, 0)], 0, 2)
    equal(counts, [1, 3], "greedy choices")
    close(means[0], 0, "first arm")
    close(means[1], 2 / 3, "observed rewards")
    equal(m.bandit([(1, 0)] * 9, 0, 1), ([8, 1], [1, 0]), "prefer arm 0")
    equal(m.bandit([(0, 1), (1, 0), (1, 1)], 0, 7), ([2, 1], [0.5, 0]), "tie")
    rng = random.Random(10)
    table = [(int(rng.random() < 0.3), int(rng.random() < 0.7)) for _ in range(1000)]
    counts, means = m.bandit(table, 0.2, 17)
    equal((counts, means), m.bandit(table, 0.2, 17), "same seed")
    equal(sum(counts), 1000, "one choice per row")
    equal(min(counts) > 1, True, "explore both arms")
    rejects(ValueError, m.bandit, [(1, 1)], 0.1, 1)
    rejects(ValueError, m.bandit, table, 1.5, 1)
    return f"1,000 simulated choices. Pulls {counts}, observed means {[round(x, 3) for x in means]}."


CHECKS = {33: bytes_check, 34: merge_check, 35: split_check, 36: next_check,
          45: score_check, 46: supervised_check, 47: preference_check, 48: bandit_check}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("week", nargs="?", type=int, choices=list(CHECKS))
    parser.add_argument("--demo", action="store_true", help="run the reference solutions")
    args = parser.parse_args()
    if args.demo:
        import reference as module
        print("Reference demonstration. Your work.py is unchanged.")
    else:
        import work as module
        print("Checking addons/language/work.py")
    failed = 0
    for week in ([args.week] if args.week else CHECKS):
        try:
            print(f"Week {week} PASS | {CHECKS[week](module)}")
        except NotImplementedError as exc:
            print(f"Week {week} TODO | Write {exc} in work.py.")
            failed += 1
        except Exception as exc:
            print(f"Week {week} FAIL | {type(exc).__name__}: {exc}")
            failed += 1
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
