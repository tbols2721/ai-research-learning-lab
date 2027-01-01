"""Incremental self-attention compared with a full causal reference, without weights."""
import argparse
import math
import torch
from torch.nn.functional import scaled_dot_product_attention


def raw_bytes(layers, batch, tokens, kv_heads, width, bytes_per_element):
    """A dense cache with no sharing, quantization metadata, padding or extra capacity."""
    return 2 * layers * batch * tokens * kv_heads * width * bytes_per_element


def incremental(q, k, v):
    """Preallocate a single layer's cache and write one token at a time."""
    keys = torch.empty_like(k)
    values = torch.empty_like(v)
    outputs = []
    for t in range(q.size(2)):
        keys[:, :, t] = k[:, :, t]
        values[:, :, t] = v[:, :, t]
        # Only the prefix exists. The current query may attend to ALL cached keys.
        available = keys[:, :, :t + 1]
        current = q[:, :, t:t + 1]
        scores = current @ available.transpose(-1, -2) / math.sqrt(q.size(-1))
        weights = scores.softmax(dim=-1)
        outputs.append(weights @ values[:, :, :t + 1])
    allocated = sum(x.numel() * x.element_size() for x in (keys, values))
    return torch.cat(outputs, dim=2), allocated


@torch.inference_mode()
def run(device):
    torch.manual_seed(21)
    if device == 'cpu':
        torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    print("Device", device, " | dtype float32 | one layer, two sequences, four heads")
    print("Tokens     Cache bytes     Maximum output difference")
    for length in (1, 7, 32, 64, 128):
        batch, heads, width = 2, 4, 32
        q, k, v = [torch.randn(batch, heads, length, width,
                                dtype=torch.float32).to(device) for _ in range(3)]
        ref = scaled_dot_product_attention(q, k, v, dropout_p=0., is_causal=True)
        actual, used = incremental(q, k, v)
        torch.testing.assert_close(ref, actual, rtol=1e-4, atol=2e-5)
        assert used == raw_bytes(1, batch, length, heads, width, k.element_size())
        print(f"{length:6}     {used:11}     {(ref - actual).abs().max().item():.3e}")
    # Negative control. If V at a later position changes, the first row must not.
    changed = v.clone()
    changed[:, :, -1] += 100.
    again, _ = incremental(q, k, changed)
    torch.testing.assert_close(again[:, :, :-1], actual[:, :, :-1])
    assert (again[:, :, -1] - actual[:, :, -1]).abs().max() > 0
    print("PASS. Prefix outputs, cache sizes and future-token check agree.")


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    device = p.parse_args().device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable. Check the container or run with --device cpu.')
    run(device)
