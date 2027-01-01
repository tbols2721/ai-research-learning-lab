"""Week exercises. Replace the raise statements with your own code.

Use Python's standard library. Keep the function signatures. The lab guide
gives the examples and formulas. Add any imports and helper functions here.
"""


# Week 33
def encode(text):
    """Return the UTF-8 bytes as a list of integer IDs."""
    raise NotImplementedError("encode")


def decode(ids):
    """Return text. Let invalid UTF-8 raise UnicodeDecodeError."""
    raise NotImplementedError("decode")


# Week 34
def merge(ids, pair, new_id):
    """Replace non-overlapping matches from left to right. Return a new list."""
    raise NotImplementedError("merge")


def learn_merges(docs, steps):
    """Return a list of tuples. Each item is one pair of token IDs.

    Start with a list of strings. Count adjacent pairs within each document.
    Pick the most frequent pair, breaking ties by smallest tuple. Give it
    ID 256, then 257, etc. Stop at steps or when no pairs remain.
    """
    raise NotImplementedError("learn_merges")


# Week 35
def split(rows, valid_families, test_families):
    """Route (family, text) tuples in order. Other families go to training.

    Return a dict with train, valid and test lists of unchanged rows.
    Reject overlapping family sets or identical text across splits after
    whitespace normalization. Raise ValueError for either violation.
    """
    raise NotImplementedError("split")


# Week 36
def shift(ids):
    """Return (input_list, target_list) for one document. Shift by one."""
    raise NotImplementedError("shift")


def bigram_nll(train_docs, eval_docs, vocab_size):
    """Return mean negative log probability per held-out adjacent pair.

    Inputs are lists of lists of IDs in range(vocab_size). Apply add-one
    smoothing and natural logs. Raise ValueError for no evaluation pairs.
    """
    raise NotImplementedError("bigram_nll")


# Week 45
def score(task, symbols, answer):
    """Return (exact_match_bool, fraction_of_expected_positions_correct).

    Use non-empty strings of symbols. The answer may be empty.
    Accept 'copy' or 'reverse'. For any other task raise ValueError.
    """
    raise NotImplementedError("score")


# Week 46
def response_nll(logits, tokens, answer_start, valid_length):
    """Average negative log probability over answer targets only.

    Row t predicts tokens[t+1]. There are len(tokens)-1 rows. Include
    targets at indices answer_start through valid_length-1. Raise ValueError
    for invalid bounds, no answer, or a wrong number of rows. Use natural logs.
    """
    raise NotImplementedError("response_nll")


# Week 47
def preference(policy, reference, beta):
    """Return (DPO loss, derivative with respect to the policy margin).

    Each input pair contains [chosen, rejected] sequence log probabilities.
    The margin is chosen minus rejected. Keep the reference fixed.
    Require beta > 0. Raise ValueError otherwise.
    """
    raise NotImplementedError("preference")


# Week 48
def bandit(rewards, epsilon, seed):
    """Return (list_of_two_counts, list_of_two_estimated_means).

    Each row gives potential rewards for two arms. Pull arm 0 then arm 1.
    Then explore uniformly with probability epsilon or choose the best
    estimated arm, preferring arm 0 for ties. Read only the selected reward.
    Use random.Random(seed). Raise ValueError for fewer than two rounds
    or epsilon outside [0, 1].
    """
    raise NotImplementedError("bandit")
