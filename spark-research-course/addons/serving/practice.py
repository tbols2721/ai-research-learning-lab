"""Write these two functions from your own equations before opening stream.py."""


def latency_ms(start, first_text, end, output_tokens):
    """Inputs are seconds and a token count. Return (ttft_ms, tpot_ms).

    Assume positive duration, ordered times, and no hidden reasoning.
    A missing time or count is None. Return None for any undefined metric.
    """
    raise NotImplementedError("Replace this line with your calculation.")


def window_rate(rows):
    """Each item is (start_seconds, end_seconds, token_count).

    Assume at least one request and positive durations. Rows can overlap.
    Return None when any count is missing. Otherwise return tokens per second.
    """
    raise NotImplementedError("Replace this line with your calculation.")


if __name__ == "__main__":
    import math

    try:
        first, per_token = latency_ms(0, 0.1, 0.4, 4)
        assert math.isclose(first, 100) and math.isclose(per_token, 100)
        assert latency_ms(0, None, 0.3, 2) == (None, None)
        assert latency_ms(0, 0.1, 0.3, 1) == (100, None)
        assert latency_ms(0, 0.1, 0.3, None) == (100, None)
        assert math.isclose(window_rate([(0.5, 0.9, 3), (0, 0.4, 4)]), 7 / 0.9)
        assert math.isclose(window_rate([(0, 2, 10), (1, 3, 5)]), 5)
        assert window_rate([(0, 1, None), (1, 2, 3)]) is None
    except NotImplementedError:
        raise SystemExit("Complete latency_ms and window_rate in practice.py first.")
    print("PASS. Explain why averaging per-request rates can give the wrong answer.")
