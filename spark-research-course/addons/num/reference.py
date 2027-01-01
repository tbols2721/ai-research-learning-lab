"""Worked answers. Read one function only after attempting it yourself."""
import numpy as np


def paired_mse(p, y):
    """11. Mean squared error for nonempty (n,) or (n,1) arrays.
    Raise ValueError for different counts, other shapes or empty input.
    """
    for a in (p, y):
        if a.size == 0 or not (a.ndim == 1 or (a.ndim == 2 and a.shape[1] == 1)):
            raise ValueError("Expected one number for each example.")
    if p.size != y.size:
        raise ValueError("Example counts differ.")
    return np.mean((p.reshape(-1) - y.reshape(-1)) ** 2)


def least_line(x, y):
    """12. Use np.linalg.lstsq for y = w*x + b. Return (w, b, rank).
    Use the minimum-norm solution if the two columns are dependent.
    """
    design = np.column_stack((x, np.ones_like(x)))
    weights, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    return weights[0], weights[1], rank


def slope(f, x, h):
    """13. Approximate the derivative of scalar f at x by a centered
    difference. Reject h <= 0 with ValueError.
    """
    if h <= 0:
        raise ValueError("Choose a positive step.")
    return (f(x + h) - f(x - h)) / (2 * h)


def line_grad(x, y, w, b):
    """14. Return (dw, db) for the mean squared loss of w*x + b.
    Inputs x and y are equally long one-dimensional vectors.
    """
    residual = w * x + b - y
    return 2 * np.mean(x * residual), 2 * np.mean(residual)


def descend(w, rate, steps):
    """15. Minimize (w - 3)**2. Return a vector containing the initial w
    followed by its value after each gradient descent update.
    """
    values = [w]
    for _ in range(steps):
        w -= rate * 2 * (w - 3)
        values.append(w)
    return np.array(values)


def loss_grad(p, y):
    """16. Return (mean squared loss, gradient with respect to p).
    Inputs satisfy week 11. Return the gradient in the original shape of p.
    """
    loss = paired_mse(p, y)
    return loss, 2 * (p - y.reshape(p.shape)) / p.size


def alarm_rates(tp, fp, fn):
    """17. From true positives, false positives and false negatives,
    return (precision, recall). Use np.nan for each undefined rate.
    """
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    return precision, recall


def trial_means(p, tosses, trials, seed):
    """18. Return one mean per trial as a vector. Use a local generator
    from np.random.default_rng(seed) and draw binomial counts.
    """
    rng = np.random.default_rng(seed)
    return rng.binomial(tosses, p, size=trials) / tosses


def nll(prob):
    """19. Return mean negative log likelihood in nats for a nonempty
    vector of true-class probabilities. Return np.inf for a zero.
    Reject nonfinite or out-of-range probabilities with ValueError.
    """
    if not np.all(np.isfinite(prob)) or np.any((prob < 0) | (prob > 1)):
        raise ValueError("Invalid probability.")
    if np.any(prob == 0):
        return np.inf
    return -np.mean(np.log(prob))


def paired_interval(a, b, draws, seed):
    """20. Return (mean of b-a, lower, upper) for paired scores.
    Draw a (draws, len(a)) table of indices with default_rng(seed).integers.
    Use the 0.025 and 0.975 quantiles of the resampled mean differences.
    """
    difference = b - a
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(a), size=(draws, len(a)))
    means = difference[indices].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return difference.mean(), lo, hi


def split_scale(X, order):
    """21. X has n rows, n a positive multiple of 20. 'order' permutes row IDs.
    Return (train_ids, validation_ids, test_ids, Z) in a 70/15/15 split of order.
    Keep Z in original row order. Standardize each feature with train-only mean
    and population std. Use divisor 1 for a constant training feature.
    """
    n = len(X)
    train, valid, test = np.split(order, [7 * n // 10, 17 * n // 20])
    mu = X[train].mean(axis=0)
    sigma = X[train].std(axis=0)
    Z = (X - mu) / np.where(sigma == 0, 1, sigma)
    return train, valid, test, Z


def fit_line(x, y, rate, steps):
    """22. From w = b = 0, run full-batch descent on mean squared loss.
    Use line_grad. Update both parameters from the same old point.
    Return (w, b).
    """
    w = b = 0.0
    for _ in range(steps):
        dw, db = line_grad(x, y, w, b)
        w, b = w - rate * dw, b - rate * db
    return w, b


def binary_loss(X, y, w):
    """23. For logits X @ w, return (mean binary log loss, gradient wrt w).
    y and w are one-dimensional. Use np.logaddexp for stability.
    """
    z = X @ w
    loss = np.mean(np.logaddexp(0, z) - y * z)
    probability = np.exp(-np.logaddexp(0, -z))
    return loss, X.T @ (probability - y) / len(y)


def choose_threshold(valid_y, valid_p, thresholds):
    """24. Return the threshold with highest validation accuracy.
    Predict 1 when probability >= threshold. Break ties by taking
    the largest threshold. Do not access test labels.
    """
    def score(t):
        return np.mean((valid_p >= t) == valid_y), t
    return max(thresholds, key=score)


def forward(X, params):
    """25. params is (W1, b1, W2, b2). Biases are 1-D. Use tanh on the
    first affine layer only. Return (hidden activations, logits).
    """
    W1, b1, W2, b2 = params
    hidden = np.tanh(X @ W1 + b1)
    return hidden, hidden @ W2 + b2


def softmax_ce(z, y):
    """26. z has shape (batch, classes). y is a vector of integer labels.
    Return (probabilities, mean cross-entropy, dloss/dz). Work in log
    space for loss. Tests include logits of -1000 and +1000.
    """
    shifted = z - z.max(axis=1, keepdims=True)
    log_p = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    prob = np.exp(log_p)
    rows = np.arange(len(y))
    loss = -np.mean(log_p[rows, y])
    dz = prob.copy()
    dz[rows, y] -= 1
    return prob, loss, dz / len(y)


def backward(X, hidden, W2, dz):
    """27. Given dloss/dz (already averaged), return (dW1, db1, dW2, db2).
    hidden is the output of tanh. Bias gradients must be one-dimensional.
    """
    dh = (dz @ W2.T) * (1 - hidden ** 2)
    return X.T @ dh, dh.sum(axis=0), hidden.T @ dz, dz.sum(axis=0)


def step(X, y, params, rate):
    """28. Return a new tuple (W1, b1, W2, b2) after one full-batch
    gradient descent step. Use weeks 25-27. Leave params unchanged.
    """
    hidden, z = forward(X, params)
    _, _, dz = softmax_ce(z, y)
    grads = backward(X, hidden, params[2], dz)
    return tuple(p - rate * g for p, g in zip(params, grads))
