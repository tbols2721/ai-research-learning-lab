# Does the model use its context?

Train a 9,416-parameter Transformer to copy a four-symbol message. Then repeat training with the message hidden. This controlled change is called an **ablation**. It tests whether access to the message helps this model predict the answer.

Allow 60–90 minutes for the exercises and a second session to reproduce your findings. You need Python and PyTorch 2.6 or later. Work from the kit root. The program generates its own data and runs offline. It saves a JSON report and discards the trained weights.

## 1. Predict the answer before reading the code

The possible symbols are 0 through 7. Token 8 marks the end of the message. For the example below, the model should copy 6, 2, 7, 0.

| Position | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Visible input | 6 | 2 | 7 | 0 | 8 | 6 | 2 | 7 |
| Hidden input | 8 | 8 | 8 | 8 | 8 | 6 | 2 | 7 |
| Next symbol scored | — | — | — | — | 6 | 2 | 7 | 0 |

At position 4 the network can see columns 0 through 4. Giving it access to column 5 would reveal the answer. During training, each later position receives the correct preceding answer. This is called **teacher forcing**.

With AI closed, write a Python function that turns any four symbols into both input rows and their shared target. Draw the 8 × 8 table of allowed attention connections. Predict the chance of guessing one symbol and the entire message uniformly at random. Record a threshold for the improvement you expect with a visible prompt.

## 2. Check the smallest run

```bash
python labs/mini_lm.py --device cpu --smoke
```

The smoke test uses one seed and eight updates. It checks wiring and may give poor accuracy. Inspect `runs/mini_lm_smoke.json`. Find the actual target and generated answer. Open `labs/mini_lm.py` and compare your function with `inputs`. Trace the dimensions of the logits before and after the slice in `train_one`.

Test the test itself. This command disables the causal mask in a disposable in-memory model. The check must detect the error.

```bash
python - <<'PY'
from labs.mini_lm import MiniLM, check_causality, make_splits
train, _, _ = make_splits()
model = MiniLM()
check_causality(model, train)
model.future.zero_()
try:
    check_causality(model, train)
except AssertionError:
    print("Pass. Removing the mask exposed future tokens.")
else:
    raise RuntimeError("Leakage went undetected.")
PY
```

A causal mask cannot repair targets shifted to the wrong column. Use the table to check the shift separately.

## 3. Run the paired comparison

On your Spark, select CUDA explicitly. For a CPU comparison, change the device and give the report a different filename.

```bash
python labs/mini_lm.py --device cuda --out runs/mini_lm.json
```

There are 4,096 possible messages. A fixed shuffle assigns 3,072 to training, 512 to validation and 512 to the final test. Each seed starts both conditions with identical weights and the same batch order. Each run uses 150 updates of 64 examples, with four scored predictions per example. Only the information in the prefix changes. Reusing an output path replaces that report.

| Metric | How to interpret it |
|---|---|
| Loss in nats | Mean negative natural log probability of the correct symbol. Uniform guesses give ln(8), about 2.079. |
| Token accuracy | Fraction of correct next-symbol choices with true preceding answers. Uniform chance is 12.5%. |
| Greedy exact | Fraction of complete messages copied correctly using the model's own previous choices. Independent uniform guesses succeed 1 time in 4,096 on average. |
| Paired difference | Visible accuracy minus hidden accuracy for the same seed. Multiply by 100 for percentage points. |

The hidden model always starts generation with the same prompt. With greedy decoding it can produce only one four-symbol answer. At most one of the 512 distinct validation messages can match it. Explain why its teacher-forced token accuracy can still exceed zero.

**Reference check.** On one CPU run, seeds 11, 23 and 37 each reached 100% validation accuracy with visible messages. Hidden token accuracy ranged from 11.04% to 12.26%. Exact numbers can vary by hardware and software. If both conditions approach 100%, inspect the shift and mask first. If neither learns, try overfitting a single batch.

## 4. Make and defend a claim

Write the three paired differences by hand. Calculate their mean and sample standard deviation. Compare your results with the JSON. The three seeds measure training variability on one fixed split. They do not measure variability across datasets.

Use AI now to challenge your explanation. Ask it to propose another way the model could solve this task and one experiment to distinguish the explanations. Select the experiment yourself.

Before opening the test set, freeze the code, settings and expected outcome. Use exactly the settings you selected on validation. For the defaults, run this once.

```bash
python labs/mini_lm.py --device cuda --final --out runs/mini_lm_test.json
```

This retrains both conditions and scores the reserved messages. Report all seeds, including failures. State the effect, a limitation and a result that would change your conclusion. A model can learn a fixed positional copying rule here. The experiment does not establish general language ability or extrapolation to longer messages.

**Independent extension.** Keep the message length fixed and reverse the target order. Write the new input and target table before editing the code. Change training, evaluation and the hidden control consistently. Use validation data for exploration and a fresh split for a new confirmatory experiment.
