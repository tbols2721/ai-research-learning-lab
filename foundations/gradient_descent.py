#!/usr/bin/env python3
"""Learn gradient descent in a terminal. Python 3.8+ with no extra packages.

Start by typing the five lines of one_step yourself. Then compare results.

    python3 gradient_descent.py
    python3 gradient_descent.py train --weight 5 --lr 0.1 --steps 3
    python3 gradient_descent.py slope
    python3 gradient_descent.py rates
    python3 gradient_descent.py practice
    python3 gradient_descent.py batch
    python3 gradient_descent.py network
    python3 gradient_descent.py token

Every lesson runs on the CPU. No model downloads or network access.
"""

import argparse
import math


# 1. Read these five calculations first. The remaining code runs experiments.
def one_step(w, x, y, learning_rate):
    prediction = w * x
    error = prediction - y
    loss = error ** 2
    gradient = 2 * error * x
    new_w = w - learning_rate * gradient
    return prediction, error, loss, gradient, new_w


def loss_at(w, x=2.0, y=6.0):
    """Recompute the loss at any weight. Use this to check the update."""
    return (w * x - y) ** 2


def train(w, x, y, learning_rate, steps):
    """Each row evaluates the current weight, then proposes the next one."""
    print(f"Input {x:g}    Target {y:g}    Learning rate {learning_rate:g}")
    print("Each row shows the loss BEFORE the update in the last column.")
    print("step    weight    prediction      error        loss    gradient     next w")
    for step in range(steps):
        pred, error, loss, grad, new_w = one_step(w, x, y, learning_rate)
        if not all(map(math.isfinite, (pred, error, loss, grad, new_w))):
            raise OverflowError
        print(f"{step:4} {w:9.6g} {pred:13.6g} {error:10.6g} {loss:11.6g}"
              f" {grad:11.6g} {new_w:10.6g}")
        if w == new_w:
            print("The update no longer changes the weight at this precision.")
            break
        w = new_w
    final = loss_at(w, x, y)
    if not math.isfinite(final):
        raise OverflowError
    print(f"After the last update    w = {w:.9g}    prediction = {w*x:.9g}"
          f"    loss = {final:.9g}")
    if x == 0:
        print("The input is zero. The prediction is zero for every weight.")
    return w


# 2. Check a derivative using predictions alone.
def central_difference(f, w, h=1e-5):
    return (f(w + h) - f(w - h)) / (2 * h)


def slope():
    print("At w = 1, the loss is 16. Move a small distance h to the right.")
    print("        h       loss at 1+h     (new loss - old loss) / h")
    for h in (1, 0.1, 0.01, 0.001, 0.0001):
        value = loss_at(1 + h)
        print(f"{h:9g} {value:17.9f} {(value - loss_at(1)) / h:28.6f}")
    print("The right-hand estimates approach -16. Now check both sides.")
    print("    w       loss      formula     centered estimate")
    for w in (1, 2.6, 3, 5):
        _, _, loss, gradient, _ = one_step(w, 2, 6, 0.1)
        estimate = central_difference(loss_at, w)
        print(f"{w:5g} {loss:10g} {gradient:12g} {estimate:21.6f}")
        assert math.isclose(gradient, estimate, abs_tol=1e-7)
    print("Equal losses at 1 and 5. Opposite gradients. Both checks agree.")


# 3. Hold the data and starting weight fixed. Change only the learning rate.
def rates():
    print("Each row starts at w = 1. The best weight is 3 for these data.")
    print("   rate      w0      w1      w2      w3      w4      w5      loss at w5")
    for lr in (0.01, 0.1, 0.125, 0.2, 0.25, 0.3):
        weights = [1.0]
        for _ in range(5):
            *_, new_w = one_step(weights[-1], 2, 6, lr)
            weights.append(new_w)
        row = "".join(f"{v:8.4f}" for v in weights)
        print(f"{lr:7g}{row} {loss_at(weights[-1]):15.6g}")
    print("At 0.20 the weight crosses 3 and gets closer. At 0.25 it cycles.")
    print("At 0.30 the distance grows. These thresholds depend on this loss.")


def practice():
    print("Use x = 2, target y = 6, starting w = 4 and learning rate = 0.10.")
    print("Enter a number or press Enter to reveal a calculation. Use q to stop.")
    questions = [
        ("Prediction", 8, "4 * 2 = 8"),
        ("Signed error", 2, "8 - 6 = 2"),
        ("Loss", 4, "2 ** 2 = 4"),
        ("Gradient", 8, "2 * error * x = 2 * 2 * 2 = 8"),
        ("Change in weight, including the sign", -0.8, "-0.10 * 8 = -0.8"),
        ("New weight", 3.2, "4 - 0.8 = 3.2"),
        ("New loss", 0.16, "(3.2 * 2 - 6) ** 2 = 0.16"),
    ]
    total = 0
    for prompt, expected, explanation in questions:
        while True:
            try:
                reply = input(prompt + "? ").strip()
            except EOFError:
                return
            if reply.lower() == "q":
                return
            if not reply:
                print("  Calculation  " + explanation)
                break
            try:
                answer = float(reply)
            except ValueError:
                print("  Enter a number such as -0.5 or press Enter for the answer.")
                continue
            if math.isclose(answer, expected, abs_tol=1e-8):
                total += 1
                print("  Correct. " + explanation)
            else:
                print("  Check this step. " + explanation)
            break
    print(f"{total} of {len(questions)} answered correctly without a reveal.")
    print("For another challenge, try the same calculation at w = 2.")


# 4. A batch contains multiple examples. Compute both slopes at the same w, b.
DATA = [(1.0, 3.0), (2.0, 5.0)]


def batch_values(w, b):
    errors = [w * x + b - y for x, y in DATA]
    n = len(DATA)
    mean_loss = sum(e ** 2 for e in errors) / n
    dw = sum(2 * e * x for e, (x, _) in zip(errors, DATA)) / n
    db = sum(2 * e for e in errors) / n
    return mean_loss, dw, db


def batch():
    w, b = 1.0, 0.0
    lr = 0.1
    print("Fit prediction = w*x + b to (1, 3) and (2, 5).")
    print("Check (3, 7) separately. This example never supplies a gradient.")
    print("step       w         b       mean loss        dw       db     pred at 3")
    for step in range(501):
        loss, dw, db = batch_values(w, b)
        if step in (0, 1, 2, 10, 50, 100, 500):
            print(f"{step:4} {w:9.5f} {b:9.5f} {loss:14.6g}"
                  f" {dw:9.4g} {db:9.4g} {3*w+b:13.6f}")
        if step < 500:
            w, b = w - lr * dw, b - lr * db
    print("Compare the fitted line with y = 2*x + 1.")
    return w, b


# 5. Backpropagate through two weights and a ReLU activation.
def network_values(u, v):
    x, y = 2.0, 6.0
    z = u * x
    hidden = max(0.0, z)
    prediction = v * hidden
    loss = (prediction - y) ** 2

    # Go backward. At z = 0 this example uses the convention ReLU'(0) = 0.
    d_prediction = 2 * (prediction - y)
    dv = d_prediction * hidden
    d_hidden = d_prediction * v
    d_z = d_hidden * (1.0 if z > 0 else 0.0)
    du = d_z * x
    return prediction, loss, du, dv


def network():
    print("prediction = v * max(0, u * 2)    target = 6    learning rate = 0.01")
    for u in (0.5, -0.5):
        v = 2.0
        pred, loss, du, dv = network_values(u, v)
        check_u = central_difference(lambda t: network_values(t, v)[1], u)
        check_v = central_difference(lambda t: network_values(u, t)[1], v)
        assert math.isclose(du, check_u, abs_tol=1e-7)
        assert math.isclose(dv, check_v, abs_tol=1e-7)
        u_new, v_new = u - 0.01 * du, v - 0.01 * dv
        new_loss = network_values(u_new, v_new)[1]
        print(f"u = {u:g}, v = {v:g}    prediction = {pred:g}    loss = {loss:g}")
        # Avoid printing minus zero for an inactive unit.
        print(f"  Backpropagation    du = {du + 0.0:g}    dv = {dv + 0.0:g}")
        print(f"  Numerical check    du = {check_u:g}    dv = {check_v:g}")
        print(f"  After one step     u = {u_new:g}    v = {v_new:g}"
              f"    loss = {new_loss:.8g}")
    print("With negative u the hidden value stays zero for small changes.")
    print("The loss is 36 even though both gradients vanish.")


# 6. A tiny next-token example with two possible tokens and one trainable score.
def token():
    print("Two possible tokens. Give the correct one score s and the other 0.")
    print("step      score    probability     -log(p)    gradient")
    score = math.log(0.2 / 0.8)  # The initial probability is 0.2.
    for step in range(6):
        p = 1.0 / (1.0 + math.exp(-score))
        loss = -math.log(p)
        gradient = p - 1.0  # Derivative of -log(sigmoid(score)).
        print(f"{step:4} {score:10.5f} {p:14.5f} {loss:11.5f} {gradient:11.5f}")
        if step < 5:
            score = score - 0.5 * gradient
    print("The target probability rises. This trains one score for one context.")
    print("A language model computes many scores from shared weights.")


def main():
    parser = argparse.ArgumentParser(description="Gradient descent from scratch.")
    lessons = parser.add_subparsers(dest="lesson")
    train_args = lessons.add_parser("train", help="run the one-weight model")
    train_args.add_argument("--weight", type=float, default=1.0)
    train_args.add_argument("--x", type=float, default=2.0)
    train_args.add_argument("--y", type=float, default=6.0)
    train_args.add_argument("--lr", type=float, default=0.1, help="learning rate")
    train_args.add_argument("--steps", type=int, default=5)
    demos = {
        "slope": (slope, "measure a slope using small changes"),
        "rates": (rates, "compare six learning rates"),
        "practice": (practice, "work through a new example with feedback"),
        "batch": (batch, "fit a weight and bias to two examples"),
        "network": (network, "check backpropagation through a hidden unit"),
        "token": (token, "train a score with a cross-entropy loss"),
    }
    for name, (_, description) in demos.items():
        lessons.add_parser(name, help=description)
    args = parser.parse_args()
    if args.lesson is None:
        train(1.0, 2.0, 6.0, 0.1, 5)
        print("Next, run python3 gradient_descent.py slope or use --help.")
    elif args.lesson == "train":
        if not all(map(math.isfinite, (args.x, args.y, args.weight, args.lr))):
            parser.error("Use finite numbers.")
        if args.steps < 1 or args.lr < 0:
            parser.error("Use at least one step and a nonnegative learning rate.")
        try:
            train(args.weight, args.x, args.y, args.lr, args.steps)
        except OverflowError:
            parser.error("The numbers grew too large. Try a smaller rate or inputs.")
    else:
        run, _ = demos[args.lesson]
        run()


if __name__ == "__main__":
    main()
