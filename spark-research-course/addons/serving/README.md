# Can you measure a streamed answer?

**Weeks 57–60 · Python 3.10 or newer · No packages required**

Run from the extracted course root. You can complete this entire exercise offline. The optional last step uses a model you already serve on your Spark. Keep your existing server settings.

## Weeks 57–58 · Predict the result

Draw the path from a request through tokenization, prompt processing (prefill), repeated generation (decode) and delivery. During decode the model can reuse earlier keys and values. Explain why a timer on the client cannot isolate time spent inside the GPU.

Use the two **synthetic** requests below. All times are seconds on the same clock. An initial role message contains no text. A text chunk can contain several tokens. The count comes from the final usage record.

| Request | Start | Role message | Text chunks arrive | Stream ends | Completion tokens |
| --- | ---: | ---: | --- | ---: | ---: |
| A | 0.00 | 0.03 | 0.10, 0.22, 0.37 | 0.40 | 4 |
| B | 0.50 | 0.52 | 0.70, 0.86 | 0.90 | 3 |

1. **Time to first token (TTFT), client proxy.** Subtract start time from the arrival of the first nonempty text chunk. Multiply by 1,000 to get milliseconds. Ignore the role message.
2. **End-to-end latency.** Measure from immediately before the request to the final stream marker. Include connection time and final metadata.
3. **Time per output token (TPOT), client estimate.** Subtract the first text time from the end time. Divide by the number of completion tokens minus one. Convert to milliseconds. Assume one initial token and no hidden reasoning. Buffering, final metadata, special tokens and multiple tokens per chunk can bias this estimate.
4. **Window throughput.** Divide the sum of completion tokens by the elapsed seconds from the earliest start to the latest end. Include the idle gap. This measures these requests at this load.

Calculate the values by hand. Then implement both functions in `addons/serving/practice.py`. Start from your equations. Write an extra test for two requests that start together.

```bash
python3 addons/serving/practice.py
```

The starter stops until you replace both placeholders. Use a tolerance for floating-point comparisons.

## Week 59 · Audit the reference

```bash
python3 addons/serving/stream.py --self-test
python3 addons/serving/stream.py
```

The default run prints JSON labeled `synthetic`. A and B take 400 ms each. Their TTFT values are 100 and 200 ms. Both TPOT estimates are 100 ms. The combined throughput is 7 / 0.9, or about 7.78 tokens/s. Explain why 7 / 0.8 gives a different result. Tiny differences in printed decimals are normal.

**Missing values.** The script prints `null` if a measure is undefined. Missing token counts remove TPOT and total throughput. Missing text removes TTFT and TPOT. A single output token or a detected reasoning stream also removes TPOT. The server may omit information about hidden tokens. Keep that limitation in your report. An incomplete response aborts the run.

**Optional observation.** Use the Spark host terminal if a compatible vLLM chat server is already running locally and is available for testing. A separate container has its own loopback interface. Replace the name with the exact served model ID. Change the port only if necessary.

```bash
python3 addons/serving/stream.py --live 'MODEL_ID' --port 8000
python3 addons/serving/stream.py --live 'MODEL_ID' --port 8000 --requests 5
```

This sends one fixed public counting prompt per request to `127.0.0.1` on the selected port, with a 32-token limit. The script makes a new connection each time. It accepts one to five sequential requests. It uses no credentials and prints only metrics. An authenticated server, a model without a chat template or an incompatible streaming format can reject this request. Keep access controls in place and use the offline lab if needed.

Keep the initial observation separate. It may already be warm. Repeated prompts may benefit from caching. Record whether generation hit its length limit. Compare counts before comparing latencies. A measurement marked `observed_loopback` covers the client and the local service together.

## Week 60 · Make a decision

Use a practice target of **150 ms to first text**. A meets it and B misses it. Report both values, the sample size, throughput and the request timing. Decide what you would test next. Do not claim a reliable 95th percentile or a service capacity from this sample. A larger follow-up would vary concurrency while holding the prompt mix and generation settings fixed.

**Use AI after your first pass.** Ask it to invent one timing trace that breaks your method. Calculate the expected answer and add the test yourself. Give the assistant only synthetic data. Keep private model details, prompts, logs and credentials local.

**Pass when** you can explain why five text chunks carried seven tokens, why the idle interval matters and why your observations cannot establish the GPU's peak throughput.
