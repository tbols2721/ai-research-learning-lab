"""Weeks 46–47. Compare two tiny float64 PyTorch examples with reference.py."""

import argparse
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

import reference


def check_answers(device):
    # Model output before any label shift. The final row has no next target.
    ids = torch.tensor([[0, 1, 2, 1, 0]], device=device)
    logits = torch.zeros((1, 5, 3), device=device, dtype=torch.float64)
    logits[0, 1, 2] = math.log(2)
    labels = ids[:, 1:].clone()
    positions = torch.arange(1, ids.shape[1], device=device)
    labels[:, (positions < 2) | (positions >= 4)] = -100
    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    def score(raw):
        return criterion(raw[:, :-1].reshape(-1, 3), labels.flatten())

    expected = reference.response_nll(logits[0, :-1].tolist(), ids[0].tolist(), 2, 4)
    loss = score(logits.requires_grad_())
    loss.backward()
    torch.testing.assert_close(loss.item(), expected, rtol=1e-10, atol=1e-12)
    # Two scored rows. For each, use (probabilities - one_hot_target) / 2.
    gradient = torch.zeros_like(logits)
    gradient[0, 1] = logits.new_tensor([1/8, 1/8, -1/4])
    gradient[0, 2] = logits.new_tensor([1/6, -1/3, 1/6])
    torch.testing.assert_close(logits.grad, gradient, rtol=1e-10, atol=1e-12)
    changed = logits.detach().clone()
    changed[0, [0, 3], 1] = 1000
    torch.testing.assert_close(score(changed), loss.detach())
    print(f"PASS  46 | mean loss {expected:.8f} | prompt and padding logit gradients zero")


def check_preference(device):
    # One prompt, two one-token answers. Only the chosen logit is trainable.
    policy = nn.Linear(1, 1, bias=False, dtype=torch.float64, device=device)
    start = math.log(0.6 / 0.4)
    with torch.no_grad():
        policy.weight.fill_(start)
    frozen = copy.deepcopy(policy).requires_grad_(False).eval()
    original = frozen.weight.clone()
    prompt = policy.weight.new_ones((1, 1))

    def log_probs(model):
        chosen = model(prompt)
        return F.log_softmax(torch.cat([chosen, torch.zeros_like(chosen)], 1), dim=1)

    beta = 0.2
    with torch.no_grad():
        fixed = log_probs(frozen)
    scores = log_probs(policy)
    margin = scores[:, 0] - scores[:, 1]
    baseline = fixed[:, 0] - fixed[:, 1]
    loss = -F.logsigmoid(beta * (margin - baseline)).mean()
    opt = torch.optim.SGD(policy.parameters(), lr=1.0)
    loss.backward()
    pair = [math.log(0.6), math.log(0.4)]
    value, grad = reference.preference(pair, pair, beta)
    torch.testing.assert_close(loss.item(), value, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(policy.weight.grad.item(), grad, rtol=1e-10, atol=1e-12)
    opt.step()
    with torch.no_grad():
        updated = log_probs(policy)
        after = (updated[:, 0] - updated[:, 1]).item()
        final = -F.logsigmoid(beta * (after - baseline)).mean().item()
    post_loss, _ = reference.preference(updated[0].tolist(), pair, beta)
    torch.testing.assert_close(final, post_loss, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(after, start - grad, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(frozen.weight, original, rtol=0, atol=0)
    if frozen.weight.grad is not None or after <= start or final >= value:
        raise AssertionError("Check the frozen model and the direction of the update.")
    print(f"PASS  47 | loss {value:.8f} -> {final:.8f} | derivative {grad:.3f} | "
          f"margin {start:.6f} -> {after:.6f} | reference unchanged")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    device = parser.parse_args().device
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable. Check the Spark container.")
    print(f"Device {device}")
    check_answers(device)
    check_preference(device)
