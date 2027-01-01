"""Your work. Complete one function a week. Keep the names and parameters."""
import numpy as np


def paired_mse(p, y):
    """11. Mean squared error for nonempty (n,) or (n,1) arrays.
    Raise ValueError for different counts, other shapes or empty input.
    """
    raise NotImplementedError


def least_line(x, y):
    """12. Use np.linalg.lstsq for y = w*x + b. Return (w, b, rank).
    Use the minimum-norm solution if the two columns are dependent.
    """
    raise NotImplementedError


def slope(f, x, h):
    """13. Approximate the derivative of scalar f at x by a centered
    difference. Reject h <= 0 with ValueError.
    """
    raise NotImplementedError


def line_grad(x, y, w, b):
    """14. Return (dw, db) for the mean squared loss of w*x + b.
    Inputs x and y are equally long one-dimensional vectors.
    """
    raise NotImplementedError


def descend(w, rate, steps):
    """15. Minimize (w - 3)**2. Return a vector containing the initial w
    followed by its value after each gradient descent update.
    """
    raise NotImplementedError


def loss_grad(p, y):
    """16. Return (mean squared loss, gradient with respect to p).
    Inputs satisfy week 11. Return the gradient in the original shape of p.
    """
    raise NotImplementedError


def alarm_rates(tp, fp, fn):
    """17. From true positives, false positives and false negatives,
    return (precision, recall). Use np.nan for each undefined rate.
    """
    raise NotImplementedError


def trial_means(p, tosses, trials, seed):
    """18. Return one mean per trial as a vector. Use a local generator
    from np.random.default_rng(seed) and draw binomial counts.
    """
    raise NotImplementedError


def nll(prob):
    """19. Return mean negative log likelihood in nats for a nonempty
    vector of true-class probabilities. Return np.inf for a zero.
    Reject nonfinite or out-of-range probabilities with ValueError.
    """
    raise NotImplementedError


def paired_interval(a, b, draws, seed):
    """20. Return (mean of b-a, lower, upper) for paired scores.
    Draw a (draws, len(a)) table of indices with default_rng(seed).integers.
    Use the 0.025 and 0.975 quantiles of the resampled mean differences.
    """
    raise NotImplementedError


def split_scale(X, order):
    """21. X has n rows, n a positive multiple of 20. 'order' permutes row IDs.
    Return (train_ids, validation_ids, test_ids, Z) in a 70/15/15 split of order.
    Keep Z in original row order. Standardize each feature with train-only mean
    and population std. Use divisor 1 for a constant training feature.
    """
    raise NotImplementedError


def fit_line(x, y, rate, steps):
    """22. From w = b = 0, run full-batch descent on mean squared loss.
    Use line_grad. Update both parameters from the same old point.
    Return (w, b).
    """
    raise NotImplementedError


def binary_loss(X, y, w):
    """23. For logits X @ w, return (mean binary log loss, gradient wrt w).
    y and w are one-dimensional. Use np.logaddexp for stability.
    """
    raise NotImplementedError


def choose_threshold(valid_y, valid_p, thresholds):
    """24. Return the threshold with highest validation accuracy.
    Predict 1 when probability >= threshold. Break ties by taking
    the largest threshold. Do not access test labels.
    """
    raise NotImplementedError


def forward(X, params):
    """25. params is (W1, b1, W2, b2). Biases are 1-D. Use tanh on the
    first affine layer only. Return (hidden activations, logits).
    """
    raise NotImplementedError


def softmax_ce(z, y):
    """26. z has shape (batch, classes). y is a vector of integer labels.
    Return (probabilities, mean cross-entropy, dloss/dz). Work in log
    space for loss. Tests include logits of -1000 and +1000.
    """
    raise NotImplementedError


def backward(X, hidden, W2, dz):
    """27. Given dloss/dz (already averaged), return (dW1, db1, dW2, db2).
    hidden is the output of tanh. Bias gradients must be one-dimensional.
    """
    raise NotImplementedError


def step(X, y, params, rate):
    """28. Return a new tuple (W1, b1, W2, b2) after one full-batch
    gradient descent step. Use weeks 25-27. Leave params unchanged.
    """
    raise NotImplementedError
