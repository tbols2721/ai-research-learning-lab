"""Independent exercise checks. Run from the course root with --help."""
import argparse
import math
import numpy as np


def close(actual, expected, tolerance=1e-7):
    a, b = np.asarray(actual), np.asarray(expected)
    if a.shape != b.shape:
        raise AssertionError(f"shape {a.shape}, expected {b.shape}")
    np.testing.assert_allclose(a, b, rtol=tolerance, atol=tolerance, equal_nan=True)


def reject(f, *args):
    try:
        f(*args)
    except ValueError:
        return
    raise AssertionError("Expected ValueError for invalid input.")


def numerical_grad(f, params):
    """Check each scalar by perturbing it in two directions."""
    work = tuple(p.copy() for p in params)
    result = []
    h = 1e-5
    for p in work:
        g = np.empty_like(p)
        for index in np.ndindex(p.shape):
            old = p[index]
            p[index] = old + h
            high = f(*work)
            p[index] = old - h
            low = f(*work)
            p[index] = old
            g[index] = (high - low) / (2 * h)
        result.append(g)
    return result


def network():
    rng = np.random.default_rng(80)
    X = np.array([[-1., -1], [-1, 1], [1, -1], [1, 1]])
    y = np.array([0, 1, 1, 0])
    params = tuple(rng.normal(0, 0.5, shape) for shape in [(2, 5), (5,), (5, 2), (2,)])
    return X, y, params


def logits(X, W1, b1, W2, b2):
    return np.tanh(X @ W1 + b1) @ W2 + b2


def xent(z, y):
    return np.mean(np.logaddexp.reduce(z, axis=1) - z[np.arange(len(y)), y])


def run(week, m):
    x = np.array([-1., 0., 1., 2.])
    y = 2 * x + 1
    if week == 11:
        p = np.array([[0.], [4.]])
        close(m.paired_mse(p, p[:, 0]), 0)
        close(m.paired_mse(np.array([1., 4.]), np.array([[2.], [2.]])), 2.5)
        close(m.paired_mse(y, y), 0)
        for a, b in [(x, y[:3]), (x[:0], x[:0]), (x.reshape(2, 2), y), (x, y[None])]:
            reject(m.paired_mse, a, b)
        return "Pairing gives 0. Unchecked broadcasting gives 8."
    if week == 12:
        close(m.least_line(x, y), (2, 1, 2))
        close(m.least_line(np.ones(4), np.full(4, 6.)), (3, 3, 1))
        return "w = 2 and b = 1. Repeating the same x reduces rank to 1."
    if week == 13:
        close(m.slope(lambda w: (w-3)**2, 1., 1e-5), -4)
        close(m.slope(lambda w: w**3, -2., 0.1), 12.01)
        for h in [0, -0.1]:
            reject(m.slope, math.sin, 1., h)
        return "Slope at w = 1 is -4. The cubic reveals the h² term."
    if week == 14:
        def f(w, b):
            return ((w * x + b - y)**2).mean()
        for w, b in [(-1., 2.), (0., -0.5), (2., 1.)]:
            expected = numerical_grad(f, [np.array(w), np.array(b)])
            close(m.line_grad(x, y, w, b), expected)
        return "Both derivatives match at three points."
    if week == 15:
        for rate in [0.1, 0.5, 1.1]:
            close(m.descend(1., rate, 4), [3 - 2*(1-2*rate)**i for i in range(5)])
        close(m.descend(0., 1., 0), [0.])
        return "Rate 0.5 reaches 3 in one step. Rate 1.1 diverges."
    if week == 16:
        for p, t in [(x[:, None], y), (x, y[:, None]), (x[:1], y[:1])]:
            def f(q):
                return np.mean([(a-b)**2 for a, b in zip(q.flat, t.flat)])
            loss, grad = m.loss_grad(p.copy(), t.copy())
            close(loss, f(p))
            close(grad, numerical_grad(f, [p])[0])
        return "Gradient has the prediction shape, including a batch of one."
    if week == 17:
        close(m.alarm_rates(8, 9, 2), [8/17, 8/10])
        close(m.alarm_rates(0, 0, 3), [np.nan, 0])
        close(m.alarm_rates(0, 3, 0), [0, np.nan])
        return "Precision = 8/17. Recall = 8/10."
    if week == 18:
        for n in [10, 100, 1000]:
            means = m.trial_means(0.4, n, 1000, 17)
            close(means, np.random.default_rng(17).binomial(n, 0.4, 1000) / n)
        return f"At n = 1000, simulated spread = {np.std(means):.4f}. Theory = {math.sqrt(.24/1000):.4f}."
    if week == 19:
        close(m.nll(np.full(4, 0.25)), math.log(4))
        close(m.nll(np.array([.8, .5, .2])), -math.log(.08)/3)
        close(m.nll(np.array([.3, 0.])), np.inf)
        for v in [-1., 2., np.nan, np.inf]:
            reject(m.nll, np.array([v]))
        return "Four equally likely labels give 1.3863 nats."
    if week == 20:
        a = np.arange(30) / 100
        close(m.paired_interval(a, a+.03, 2000, 71), [.03]*3)
        # Construct paired samples directly, without the student's vectorization.
        b = a + np.linspace(-.02, .04, 30)
        rng = np.random.default_rng(19)
        samples = []
        for ids in rng.integers(0, 30, (2000, 30)):
            samples.append(b[ids].mean() - a[ids].mean())
        answer = m.paired_interval(a, b, 2000, 19)
        close(answer, [.01, *np.percentile(samples, [2.5, 97.5])])
        return f"Paired gain = {answer[0]:.4f}. Percentile interval [{answer[1]:.4f}, {answer[2]:.4f}]."
    if week == 21:
        rng = np.random.default_rng(37)
        for n in [20, 40]:
            X = rng.normal(size=(n, 3))
            X[:, 1] = 2.
            order = rng.permutation(n)
            train, valid, test, Z = m.split_scale(X.copy(), order.copy())
            for got, exp in zip((train, valid, test), np.split(order, [14*n//20, 17*n//20])):
                close(got, exp)
            vals = X[train]
            scale = vals.std(axis=0)
            scale[1] = 1
            close(Z, (X - vals.mean(axis=0)) / scale)
            X[test] += 1e6
            Z2 = m.split_scale(X, order)[3]
            close(Z[train], Z2[train])
        return "Changing test features by a million leaves training rows unchanged."
    if week == 22:
        close(m.fit_line(x, y, 0.1, 1), [0.7, 0.4])
        close(m.fit_line(x, y, 0.1, 250), [2, 1])
        close(m.fit_line(x, -y, 0.1, 250), [-2, -1])
        return "First update gives (0.7, 0.4). The fit converges to (2, 1)."
    if week == 23:
        X = np.column_stack((x, np.ones_like(x)))
        targets = np.array([1., 0., 0., 1.])
        def f(w):
            return np.mean(np.logaddexp(0, (1-2*targets)*(X@w)))
        for w in [np.array([.3, -.8]), np.array([1000., 0.])]:
            loss, grad = m.binary_loss(X, targets, w.copy())
            close(loss, f(w))
            close(grad, numerical_grad(f, [w])[0])
        return "Both loss and gradient stay finite at extreme logits."
    if week == 24:
        t = np.array([.7, .3, .5])
        close(m.choose_threshold(np.array([0, 1, 1]), np.array([.4, .5, .9]), t), .5)
        close(m.choose_threshold(np.array([0, 1]), np.array([.2, .9]), t), .7)
        return "A tie selects 0.7 even when the candidate list is unsorted."
    X, y, params = network()
    if week == 25:
        hidden, z = m.forward(X, params)
        close(hidden, [np.tanh(row @ params[0] + params[1]) for row in X])
        close(z, logits(X, *params))
        return "Four rows go through five hidden units to two scores each."
    if week == 26:
        z = np.array([[.2, .3, .1], [-1., 2., .1]])
        for scores in [z, z + np.array([[1000.], [-1000.]]), np.array([[1000., -1000.], [1., 1.]])]:
            t = np.array([1, 0])
            prob, loss, dz = m.softmax_ce(scores.copy(), t)
            close(prob, np.exp(scores - np.logaddexp.reduce(scores, axis=1)[:, None]))
            close(loss, xent(scores, t))
            close(dz, numerical_grad(lambda s: xent(s, t), [scores])[0])
        return "A true label 2000 below the best score still has a finite loss."
    if week == 27:
        hidden = np.tanh(X @ params[0] + params[1])
        upstream = np.random.default_rng(41).normal(size=(4, 2))
        target = numerical_grad(lambda *p: (upstream * logits(X, *p)).sum(), params)
        grads = m.backward(X, hidden, params[2], upstream)
        if len(grads) != 4:
            raise AssertionError("Return four gradient arrays.")
        for actual, expected in zip(grads, target):
            close(actual, expected)
        return "All 27 weight and bias derivatives match centered differences."
    if week == 28:
        def loss(*p):
            return xent(logits(X, *p), y)
        initial = tuple(p.copy() for p in params)
        expected = numerical_grad(loss, initial)
        updated = m.step(X, y, params, .25)
        if not isinstance(updated, tuple) or len(updated) != 4:
            raise AssertionError("Return a tuple of four arrays.")
        for old, base, new, g in zip(params, initial, updated, expected):
            close(old, base)
            close(new, base - .25*g)
        params = updated
        for _ in range(399):
            params = m.step(X, y, params, .25)
        close(logits(X, *params).argmax(axis=1), y)
        return f"XOR training loss {loss(*initial):.4f} to {loss(*params):.4f}. All four labels fit."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("week", type=int, nargs="?", choices=range(11, 29), metavar="WEEK",
                        help="choose a week from 11 to 28, or omit to run all")
    parser.add_argument("--demo", action="store_true", help="run worked answers without importing student.py")
    args = parser.parse_args()
    if args.demo:
        import reference as module
        print("REFERENCE DEMO | This does not test your work.")
    else:
        import student as module
        print("YOUR CODE | addons/num/student.py")
    failures = 0
    for week in [args.week] if args.week else range(11, 29):
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                result = run(week, module)
            print(f"{week} PASS   {result}")
        except NotImplementedError:
            failures += 1
            print(f"{week} TODO   Complete the function and any prerequisite in student.py.")
        except Exception as exc:
            failures += 1
            print(f"{week} CHECK  {type(exc).__name__} {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
