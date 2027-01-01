"""Reference solutions. Try each problem and its tests before reading these."""
import csv
import io
import math
import sys


def area(width, height):
    result = width * height
    return result


# Week 1
def hours(runs, minutes):
    total_minutes = runs * minutes
    return total_minutes / 60


def squared_error(pred, target):
    error = pred - target
    return error * error


# Week 2
def count_at_least(scores, threshold):
    count = 0
    for score in scores:
        if score >= threshold:
            count += 1
    return count


def mean(values):
    if len(values) == 0:
        raise ValueError("empty list")
    total = 0
    for value in values:
        total += value
    return total / len(values)


# Week 3
def mse(pred, target):
    if len(pred) == 0 or len(pred) != len(target):
        raise ValueError("expected two nonempty lists of the same length")
    errors = []
    for p, t in zip(pred, target):
        errors.append(squared_error(p, t))
    return mean(errors)


# Week 4
def test_mse(function):
    assert function([1, 4], [1, 4]) == 0
    assert function([1, 4], [2, 2]) == 2.5
    try:
        function([], [])
    except ValueError:
        pass
    else:
        raise AssertionError("accepted empty lists")
    try:
        function([1, 2], [1])
    except ValueError:
        pass
    else:
        raise AssertionError("accepted unequal lengths")


# Week 5
def linear(x, w, b):
    return w * x + b


def inverse(y, w, b):
    if w == 0:
        raise ValueError("zero slope has no unique inverse")
    return (y - b) / w


def exponent_table(exponents):
    rows = []
    for exponent in exponents:
        size = 2 ** exponent
        rows.append((exponent, size, math.log2(size)))
    return rows


# Week 6
def read_runs(path):
    groups = {}
    rejected = []
    with open(path, encoding="utf-8", newline="") as source:
        reader = csv.reader(source)
        if next(reader, None) != ["run", "step", "loss"]:
            raise ValueError("expected header run,step,loss")
        for row in reader:
            try:
                name, step_text, loss_text = row
                name = name.strip()
                step = int(step_text)
                loss = float(loss_text)
                if not name or step < 0 or not math.isfinite(loss):
                    raise ValueError("invalid row")
            except ValueError:
                rejected.append(reader.line_num)
                continue
            if name not in groups:
                groups[name] = []
            groups[name].append(loss)
    return groups, rejected


# Week 7
def repeated_counts(tokens):
    counts = {}
    for token in tokens:
        counts[token] = tokens.count(token)
    return counts


def one_pass_counts(tokens):
    counts = {}
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1
    return counts


# Week 8
def summary(groups):
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["run", "mean_loss"])
    for name in sorted(groups):
        writer.writerow([name, f"{mean(groups[name]):.6f}"])
    return output.getvalue()


def main(args):
    if len(args) != 1:
        print("Usage: python3 foundations.py FILE.csv", file=sys.stderr)
        return 2
    path = args[0]
    try:
        groups, rejected = read_runs(path)
    except (OSError, ValueError) as error:
        print(f"Cannot read {path}: {error}", file=sys.stderr)
        return 2
    print(summary(groups), end="")
    print(f"Rejected rows: {len(rejected)}", file=sys.stderr)
    return 0


# Week 9
def dot(a, b):
    if len(a) == 0 or len(a) != len(b):
        raise ValueError("expected two nonempty vectors of the same length")
    total = 0
    for x, y in zip(a, b):
        total += x * y
    return total


def norm(a):
    return math.sqrt(dot(a, a))


def cosine(a, b):
    denominator = norm(a) * norm(b)
    if denominator == 0:
        raise ValueError("zero vector has no direction")
    return dot(a, b) / denominator


def rank_vectors(query, vectors):
    indices = list(range(len(vectors)))
    return sorted(indices, key=lambda i: cosine(query, vectors[i]), reverse=True)


# Week 10
def shape(rows):
    if not rows or not rows[0]:
        raise ValueError("matrix needs at least one row and one column")
    width = len(rows[0])
    for row in rows:
        if len(row) != width:
            raise ValueError("matrix has uneven row lengths")
    return len(rows), width


def matmul(a, b):
    m, k = shape(a)
    other_k, n = shape(b)
    if k != other_k:
        raise ValueError("incompatible inner dimensions")
    result = []
    for i in range(m):
        row = []
        for j in range(n):
            value = 0
            for t in range(k):
                value += a[i][t] * b[t][j]
            row.append(value)
        result.append(row)
    return result


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
