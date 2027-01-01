# Inference lab | weeks 57-60

**Question.** Will a growing key-value (KV) cache produce the same attention output as a complete causal calculation?

A language model processes a prompt, then generates one token at a time. Each layer can retain the keys and values from earlier positions. It compares the newest query with those keys. The script uses projected random tensors for one layer. It checks the math and byte count. It makes no claim about the speed of a complete language model.

## Calculate before coding

Assume a dense, fully occupied cache, no shared prefix and one data type. Budget the raw bytes by multiplying these factors.

    2 × layers × sequences × tokens × KV heads × head width × bytes per element

The first 2 is for keys and values. Use KV heads even when the number of query heads differs. For one layer, two sequences, 32 tokens, four KV heads, a head width of 32 and four-byte floats, calculate the total. Double only the token count. What else would you need to know to estimate total server memory?

## Write the reference independently

1. Write down the shape [batch, heads, sequence, width] for each tensor. For a query at position 2, list every key it may use with zero-based positions.
2. Create one complete causal attention output. Then fill a preallocated cache for one position at a time. Slice only the populated prefix. A single new query may see the entire available prefix. Applying an upper-left triangular mask of shape [1, t] would incorrectly hide all but its first key.
3. Compare the two results at **every** position. Modify the last value only. Confirm that earlier outputs stay the same.
4. Run the supplied implementation from the kit root.

```bash
python labs/cache.py --device cpu
python labs/cache.py --device cuda
```

Expect 65,536 raw bytes at 32 tokens and 131,072 at 64. The numerical difference must fit the stated tolerances. Explain why comparing just the last output could miss a failure.

## Move from an operation to a serving experiment

Keep the reference code. In a separate file compare preallocated storage with repeatedly concatenating tensors. Check values before timing. Use fixed inputs, warm-ups and synchronization around timed GPU runs. Record the differences for at least three prefix lengths. Ask an assistant to critique timing boundaries only after drafting your method.

For your own vLLM service, work separately from the lab container. Use its existing client and only a server you control while idle. Do not change the deployment settings for this exercise. Run the same public prompts at concurrency 1 first. Move to 2 only if there is headroom. Hold token limits and sampling fixed. Separate cold and warm requests. For a useful p95 estimate, gather many observations, for example 100 or more per setting, and report the count. Track time to first generated token, time per subsequent token, total latency, output tokens per second across the window, failed requests and memory pressure. Check actual generated token counts. Streaming chunks may contain several tokens. If your client records only chunks, label your first event as first content chunk. See the [vLLM serving benchmark options](https://docs.vllm.ai/en/stable/cli/bench/serve/) for the matching version.

If the server is busy or unavailable, create a small hypothetical table of arrival, first content time, finish time and token count. Calculate all metrics on paper. Label those numbers as simulated. The cache lab works without any running model.
