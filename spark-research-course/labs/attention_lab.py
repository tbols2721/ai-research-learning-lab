"""Can the model see the future? A short lab with one attention head.

Run with Python 3 and NumPy. No GPU, downloads, or model weights are needed.

    python3 labs/attention_lab.py             # Predict, run, and review
    python3 labs/attention_lab.py --check     # Test your own reference function
    python3 labs/attention_lab.py --report    # Show the results without prompts

The data have three positions. Each query and key has two features. Each
value is a single number. Positions in the lesson start at 1. Python indexes
start at 0. Each position may see itself and every earlier position.
"""

import argparse
import sys
import numpy as np


# LEARNING MODE. Edit only this function for the coding exercise.
def my_reference(values):
    """Return the mean of each prefix when all attention scores are equal.

    Example: [4, 8] gives [4, 6]. Use a loop. Avoid the attention functions
    below. At each step, sum only the values seen so far and divide by their
    count. Return one number for each position. Do not round the results.
    """
    raise NotImplementedError("Replace this line with your loop.")


def check_reference():
    cases = [
        ([4], [4]),
        ([2, 4, 12], [2, 3, 6]),
        ([2, 4, 42], [2, 3, 16]),
        ([6, -4, 1, 0], [6, 1, 1, 0.75]),
        ([1, 2, 2], [1, 1.5, 5 / 3]),
    ]
    for values, expected in cases:
        try:
            actual = np.asarray(my_reference(values.copy()), dtype=float)
        except NotImplementedError:
            print("Open this file and complete my_reference near the top.")
            return 1
        if actual.shape != (len(values),) or not np.allclose(actual, expected):
            print(f"Check {values}. Expected {expected}. Received {actual}.")
            return 1
    print("PASS. Your loop matched all five examples with equal scores.")
    print("Next, run the lab. See why equal scores alone cannot test all bugs.")
    return 0


# PRODUCTION MODE. Treat these as three proposed implementations to review.
# Each uses the same code with a different choice of mask or normalization.
def attention(q, k, v, *, axis=-1, reverse=False):
    def rms_norm(x):
        mean_square = np.mean(x * x, axis=axis, keepdims=True)
        return x / np.sqrt(mean_square + 1e-8)

    scores = rms_norm(q) @ rms_norm(k).T / np.sqrt(q.shape[1])
    visible = np.tril(np.ones_like(scores, dtype=bool))
    if reverse:
        visible = visible.T
    masked = np.where(visible, scores, -np.inf)
    weights = np.exp(masked - masked.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    return weights @ v


candidates = {"A": {"axis": 0}, "B": {"reverse": True}, "C": {}}


def examples():
    q = np.ones((3, 2))
    v = np.array([2., 4., 12.])
    later_value = np.array([2., 4., 42.])
    k = np.array([[1., 2.], [2., 1.], [1., 1.]])
    later_key = k.copy()
    later_key[2] = [10., 1.]
    for name, settings in candidates.items():
        def run(keys, values):
            return attention(q, keys, values, **settings)
        yield name, run(q, v), run(q, later_value), run(k, v), run(later_key, v)


def same(a, b):
    return np.allclose(a, b, rtol=1e-10, atol=1e-10)


def ask(prompt, interactive):
    if interactive:
        input("\n" + prompt + "  [Enter to reveal] ")


def lesson(interactive):
    print("""LEARNING MODE    |    What can each position see?

A query asks which earlier or current positions matter. Each key helps
give its position a score. The output is a weighted average of the values.
When all visible scores are equal, the weights are equal too.

The values are [2, 4, 12]. All queries and keys are identical.
Position 1 sees [2]. Position 2 sees [2, 4]. Position 3 sees all three.
Calculate the three outputs. Now replace 12 with 42 and calculate again.""")
    ask("Write both predictions.", interactive)
    print("""
Before     [2, 3,  6]     The last output is (2 + 4 + 12) / 3.
After      [2, 3, 16]     The last output is (2 + 4 + 42) / 3.

Only the third output can change. Try writing my_reference at the top
of this file and run python3 labs/attention_lab.py --check to test it.""")
    ask("Which outputs will you check to detect a leak?", interactive)
    rows = list(examples())
    print("""
PRODUCTION MODE    |    Review three candidates

Test 1 changes only the last value. Check the first two outputs.
Candidate    Before               After                Matches both""")
    for name, before, after, _, _ in rows:
        passed = same(before, [2, 3, 6]) and same(after, [2, 3, 16])
        print(f"    {name}        {str(before.tolist()):21}{str(after.tolist()):21}"
              f"{'PASS' if passed else 'FAIL'}")
    print("""
Test 2 changes only the last key. Reset the values to [2, 4, 12].
Every query is [1, 1]. The first two keys are [1, 2] and [2, 1].
Change the third key from [1, 1] to [10, 1]. A correct implementation
normalizes each key separately. Position 2 must still give equal weight
to the first two values.""")
    ask("Predict the second output before and after the change.", interactive)
    print("""
Candidate    Position 2 before    Position 2 after    Both equal 3""")
    for name, _, _, before, after in rows:
        passed = same([before[1], after[1]], [3., 3.])
        print(f"    {name}            {before[1]:8.4f}             {after[1]:8.4f}"
              f"          {'PASS' if passed else 'FAIL'}")
    ask("Which candidate would you keep? Explain both failures.", interactive)
    print("""
REVIEW

A uses the correct mask. It normalizes each feature across all positions.
The last key changes the scale of earlier keys before the mask is applied.
Changing a value alone misses this bug.

B reverses the mask. Position 1 can see all three values.

C passes both checks. Each row contains one token. The last axis holds
its features, so axis=-1 normalizes each token independently.

These checks cover two specific faults. To extend the test, change the
last query or try longer sequences. Compare every earlier output.
A lower training loss alone cannot tell you whether the model saw the answer.""")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test causal attention with three tokens.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="test your reference loop")
    group.add_argument("--report", action="store_true", help="print the complete example")
    args = parser.parse_args()
    if args.check:
        sys.exit(check_reference())
    sys.exit(lesson(sys.stdin.isatty() and not args.report))
