# Two matched experiments with one tiny Transformer

Use Python 3.10+ and PyTorch. The model, data split and four-symbol copy task come from [the copy lab](mini_lm.md). Commands use a terminal inside the course container. For CPU practice change cuda to cpu. The supplied runs score whole messages. All use a visible prompt. This is a teaching task.

## Week 41. Write the plan first

Copy [the experiment template](../templates/experiment.md). Define the unit of comparison. The two conditions for one seed start with identical weights and see the same mini-batches. Measure the fraction of 512 validation messages reproduced exactly with greedy decoding. Count a message with one wrong symbol as a failure. Predict which variant will win. Specify a threshold before computing the result.

## Week 42. Remove position information

Draw the path from token IDs to the first attention block. Add a Boolean option that leaves the position table allocated and skips only its addition to token embeddings. If you reinitialize the whole model, the comparison can change other weights. Implement both the switch and a test for identical starting weights. Masking still carries order information. Avoid claiming to have removed all information about position.

Run your own pair before reading labs/paired.py. Use the reference as a check. It creates a new file and refuses to overwrite an old one.

```bash
python3 labs/paired.py --device cuda --factor position --out runs/position.json
```

Compare with examples/position_cpu.json from an x86 CPU run. The program reports the baseline minus the variant in percentage points. The JSON stores fractions. A result of 0.01 is one percentage point. Check that the training steps, width, seeds, number of runs and split agree. To study position-specific errors, compare each generated token with its matching target column and average over examples. Keep this analysis secondary.

## Weeks 43 and 44. Change one factor and report

In a working copy of labs/text_lm.py, change only the width in the small preset. Try 64, 128 and 192 with four heads. That keeps width divisible by the number of heads. Keep all other settings fixed. Use identical data and seeds. Score the same validation windows. Estimate the third loss from the first two before running the third. Plot the raw points. Include the parameter counts, number of target bytes and elapsed time. Refer to [the text guide](text_lm.md) for the limits of this exercise.

## Weeks 69 to 72. Design your own follow-up

First choose a question. If you choose attention scaling, the script provides this reference design. Adapt it using an independent plan. The copy and text datasets have already appeared during the course. Make a fresh untouched evaluation set for a new confirmatory study if you saw earlier test results.

1. In week 69, specify an effect size and a failure policy. Compare scaled attention with unscaled attention on the copy task. Keep position embeddings in both versions. Register the sign of the effect as scaled minus unscaled.
2. In week 70, check the wiring on seed 11. Use a separate validation pilot to decide whether the budget creates a ceiling. Freeze the budget. Archive assumptions and planned analysis.
3. In week 71, train both versions for each of five fresh seeds. Compare the same held-out messages per pair. Retain raw differences and failed attempts. Use a single final evaluation only after locking all choices. The --final option retrains the same design and changes the evaluation split. It does not load earlier checkpoints. Verify the training history matches or explain any differences.
4. In week 72, explain what finding would have changed your decision. Include the error distribution, a limitation, a clean rerun command and the next question.

```bash
python3 labs/paired.py --device cuda --factor scale --smoke --out runs/wiring.json
python3 labs/paired.py --device cuda --factor scale --steps 100 --seeds 11 --out runs/pilot.json
python3 labs/paired.py --device cuda --factor scale --steps 100 --seeds 101 103 107 109 113 --out runs/study.json
```

If you selected a different budget, update both study commands before use. Run this last command only for a planned final test on a split you have kept untouched.

```bash
python3 labs/paired.py --device cuda --factor scale --steps 100 --seeds 101 103 107 109 113 --final --out runs/final.json
```

**AI use.** Start by checking the tensor shapes and the switch yourself. After one complete pair, ask an assistant to audit the configurations or build a comparison table from saved records. Reject any change to the metric, target shift, split or exclusions unless you explicitly revise the plan and label the new study.
