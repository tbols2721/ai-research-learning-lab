"""Compare with your own solution after predicting each result."""

import math
import random
from collections import Counter


def encode(text):
    return list(text.encode("utf-8"))


def decode(ids):
    return bytes(ids).decode("utf-8")


def merge(ids, pair, new_id):
    result = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            result.append(new_id)
            i += 2
        else:
            result.append(ids[i])
            i += 1
    return result


def learn_merges(docs, steps):
    streams = [encode(text) for text in docs]
    rules = []
    for new_id in range(256, 256 + steps):
        counts = Counter()
        for ids in streams:
            counts.update(zip(ids, ids[1:]))
        if not counts:
            break
        pair = min(counts, key=lambda p: (-counts[p], p))
        rules.append(pair)
        streams = [merge(ids, pair, new_id) for ids in streams]
    return rules


def split(rows, valid_families, test_families):
    if set(valid_families) & set(test_families):
        raise ValueError("a family belongs to two splits")
    result = {"train": [], "valid": [], "test": []}
    seen = {}
    for family, text in rows:
        name = "train"
        if family in valid_families:
            name = "valid"
        elif family in test_families:
            name = "test"
        normalized = " ".join(text.split())
        if normalized in seen and seen[normalized] != name:
            raise ValueError("duplicate text in different splits")
        seen[normalized] = name
        result[name].append((family, text))
    return result


def shift(ids):
    return ids[:-1], ids[1:]


def bigram_nll(train_docs, eval_docs, vocab_size):
    contexts, pairs = Counter(), Counter()
    for doc in train_docs:
        for previous, target in zip(*shift(doc)):
            contexts[previous] += 1
            pairs[previous, target] += 1
    total = 0.0
    count = 0
    for doc in eval_docs:
        for previous, target in zip(*shift(doc)):
            prob = (pairs[previous, target] + 1) / (contexts[previous] + vocab_size)
            total -= math.log(prob)
            count += 1
    if not count:
        raise ValueError("no evaluation pairs")
    return total / count


def score(task, symbols, answer):
    if task not in ("copy", "reverse"):
        raise ValueError("unknown task")
    expected = symbols if task == "copy" else symbols[::-1]
    correct = sum(a == b for a, b in zip(expected, answer))
    return answer == expected, correct / len(expected)


def response_nll(logits, tokens, answer_start, valid_length):
    if not 1 <= answer_start < valid_length <= len(tokens):
        raise ValueError("invalid answer bounds")
    if len(logits) != len(tokens) - 1:
        raise ValueError("expected one row per next-token target")
    losses = []
    for index in range(answer_start, valid_length):
        row = logits[index - 1]
        top = max(row)
        normalizer = math.log(sum(math.exp(x - top) for x in row))
        losses.append(normalizer - (row[tokens[index]] - top))
    return math.fsum(losses) / len(losses)


def preference(policy, reference, beta):
    if beta <= 0:
        raise ValueError("beta must be positive")
    policy_margin = policy[0] - policy[1]
    ref_margin = reference[0] - reference[1]
    z = beta * (policy_margin - ref_margin)
    # Softplus(-z) and its derivative, using only nonpositive exponents.
    t = math.exp(-abs(z))
    loss = max(0.0, -z) + math.log1p(t)
    grad = -beta * (t if z >= 0.0 else 1.0) / (1.0 + t)
    return loss, grad


def bandit(rewards, epsilon, seed):
    if len(rewards) < 2 or not 0 <= epsilon <= 1:
        raise ValueError("need two rounds and epsilon between 0 and 1")
    rng = random.Random(seed)
    counts = [0, 0]
    means = [0.0, 0.0]
    for t, row in enumerate(rewards):
        if t < 2:
            arm = t
        elif rng.random() < epsilon:
            arm = rng.randrange(2)
        else:
            arm = 0 if means[0] >= means[1] else 1
        reward = row[arm]
        counts[arm] += 1
        means[arm] += (reward - means[arm]) / counts[arm]
    return counts, means
