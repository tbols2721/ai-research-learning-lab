"""Weeks 57-60. Run offline by default. Use --live MODEL only on your own host."""

import argparse
import http.client
import json
from dataclasses import dataclass
from time import perf_counter


@dataclass(frozen=True)
class Trace:
    # All times use the same monotonic clock, in seconds.
    start: float
    first: float | None
    end: float
    tokens: int | None
    chunks: int
    reasoning: bool = False
    truncated: bool = False


def measure(row):
    """Return client measurements. Unknown or undefined metrics use JSON null."""
    elapsed = row.end - row.start
    if elapsed <= 0:
        raise ValueError("The request duration must be positive.")
    ttft = tpot = None
    if row.first is not None:
        if not row.start <= row.first <= row.end:
            raise ValueError("First content must arrive within the request.")
        ttft = (row.first - row.start) * 1000
        if row.tokens is not None and row.tokens > 1 and not row.reasoning:
            tpot = (row.end - row.first) * 1000 / (row.tokens - 1)
    return {
        "completion_tokens": row.tokens,
        "text_chunks": row.chunks,
        "reasoning_detected": row.reasoning,
        "length_limit_reached": row.truncated,
        "ttft_ms_proxy": ttft,
        "tpot_ms_estimate": tpot,
        "end_to_end_ms": 1000 * elapsed,
    }


def report(rows, source):
    """Count all completion tokens over one wall-clock window, including gaps."""
    if not rows:
        raise ValueError("Provide at least one completed request.")
    window = max(r.end for r in rows) - min(r.start for r in rows)
    results = [measure(r) for r in rows]
    throughput = None
    if all(r.tokens is not None for r in rows):
        throughput = sum(r.tokens for r in rows) / window
    return {
        "source": source,
        "window_seconds": window,
        "window_completion_tokens_per_second": throughput,
        "requests": results,
    }


def read_events(start, events):
    """Read one-choice chat events. Never save the content or the request."""
    first = tokens = None
    chunks = 0
    reasoning = truncated = False
    for at, data in events:
        if data == "[DONE]":
            return Trace(start, first, at, tokens, chunks, reasoning, truncated)
        obj = json.loads(data)
        if "error" in obj:
            raise ValueError("Server reported an error.")
        usage = obj.get("usage") or {}
        count = usage.get("completion_tokens")
        if type(count) is int and count >= 0:
            tokens = count
        details = usage.get("completion_tokens_details") or {}
        if details.get("reasoning_tokens"):
            reasoning = True
        for choice in obj.get("choices", []):
            delta = choice.get("delta") or {}
            if delta.get("reasoning_content") or delta.get("reasoning"):
                reasoning = True
            text = delta.get("content")
            if isinstance(text, str) and text:
                chunks += 1
                if first is None:
                    first = at
            if choice.get("finish_reason") == "length":
                truncated = True
    raise ValueError("Incomplete stream. No final marker.")


def demo():
    """Two synthetic streams. A chunk can carry multiple tokens."""
    role = '{"choices":[{"delta":{"role":"assistant","content":""}}]}'
    text = '{"choices":[{"delta":{"content":"x"}}]}'
    pair = '{"choices":[{"delta":{"content":"y z"}}]}'
    a = [(0.03, role), (0.10, text), (0.22, pair), (0.37, text),
         (0.39, '{"choices":[],"usage":{"completion_tokens":4}}'),
         (0.40, "[DONE]")]
    b = [(0.52, role), (0.70, text), (0.86, pair),
         (0.89, '{"choices":[],"usage":{"completion_tokens":3}}'),
         (0.90, "[DONE]")]
    return [read_events(0.0, a), read_events(0.5, b)]


def timed_lines(response, start):
    """Accept one JSON payload per SSE data line, as used in this lab."""
    while True:
        line = response.readline(65537)
        at = perf_counter()
        if not line:
            break
        if len(line) > 65536 or at - start > 120:
            raise ValueError("Stream exceeded the lab limits.")
        if line.startswith(b"data:"):
            yield at, line[5:].strip().decode("utf-8")


def live(model, port):
    """One loopback POST. No redirects, credentials, automatic retries or proxies."""
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": "Count from 1 to 12 using commas."}],
        "temperature": 0,
        "max_tokens": 32,
        "stream": True,
        "stream_options": {"include_usage": True},
    })
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        start = perf_counter()
        conn.request("POST", "/v1/chat/completions", body,
                     {"Content-Type": "application/json", "Accept": "text/event-stream"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError("The local endpoint did not return HTTP 200.")
        return read_events(start, timed_lines(response, start))
    finally:
        conn.close()


def self_test():
    import math
    a, b = demo()
    measurements = report([a, b], "synthetic")
    assert (a.tokens, a.chunks, b.tokens, b.chunks) == (4, 3, 3, 2)
    assert math.isclose(measure(a)["ttft_ms_proxy"], 100)
    assert math.isclose(measure(b)["ttft_ms_proxy"], 200)
    assert math.isclose(measure(b)["tpot_ms_estimate"], 100)
    assert math.isclose(measurements["window_completion_tokens_per_second"], 7 / 0.9)
    unknown = read_events(0, [(0.1, '{"choices":[{"delta":{"content":"x"}}]}'),
                              (0.4, "[DONE]")])
    assert report([a, unknown], "synthetic")["window_completion_tokens_per_second"] is None
    assert measure(unknown)["tpot_ms_estimate"] is None
    assert measure(Trace(0, 0.1, 0.4, 1, 1))["tpot_ms_estimate"] is None
    assert measure(Trace(0, None, 0.4, 0, 0))["ttft_ms_proxy"] is None
    assert measure(Trace(0, 0.1, 0.4, 4, 2, True))["tpot_ms_estimate"] is None
    try:
        read_events(0, [(0.2, '{}')])
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted an incomplete stream.")
    print("PASS. Offline timing, usage, missing values and incomplete streams.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", metavar="MODEL", help="Opt in to requests to 127.0.0.1")
    mode.add_argument("--self-test", action="store_true", help="Run offline checks")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--requests", type=int, default=1, help="Sequential requests, 1 to 5")
    args = parser.parse_args()
    if not 1 <= args.requests <= 5 or not 1 <= args.port <= 65535:
        parser.error("Use 1 to 5 requests and a valid port.")
    if args.self_test:
        self_test()
        return
    if args.live is None:
        if args.requests != 1 or args.port != 8000:
            parser.error("Only live mode accepts custom request counts or ports.")
        result = report(demo(), "synthetic")
    else:
        if not args.live.strip():
            parser.error("Specify your local served model name.")
        try:
            rows = [live(args.live, args.port) for _ in range(args.requests)]
            result = report(rows, "observed_loopback")
        except (OSError, http.client.HTTPException, ValueError, KeyError, AttributeError, TypeError):
            parser.exit(1, "No results. Check the local model, port and streaming support. "
                           "The lab requires a complete stream and an endpoint without authentication.\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
