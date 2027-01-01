# Research plan and experiment record

Copy this file for each question. Write sections 1 to 3 before collecting the comparison. Commit the plan, or keep a dated copy. Add a change log if you revise it.

## 1. Decision

- The question in one sentence
- The action this result could change
- Baseline and proposed change
- Predicted direction, smallest useful effect and a result that would disprove the claim
- Primary metric, units, denominator and when to stop
- What I will hold constant and how I will check it

## 2. Data and compute

- Source, permission to use, content hash and split rule
- Unit of independence, split overlap checks, validation vs final test
- Inputs, examples, tokens, batch size, updates, seeds and randomization
- Hardware, memory headroom, CPU threads, driver, framework, container digest and precision
- Warm-up, timing boundaries, repeats or seeds, comparison method and treatment of failures
- Maximum runtime, memory and stop criteria

## 3. Verification

- Hand calculation and independent implementation
- Tolerance with justification
- Negative control or a deliberately planted bug that must fail
- Small pilot result and edits before freezing the configuration

## 4. Execution record

- Date, exact commands, revision, changed files, output paths and environment
- All attempted runs, including interrupted or failed ones

| Run | Condition | Seed | Metric and units | Elapsed time | Peak memory type and bytes | Notes |
|---|---|---:|---:|---:|---:|---|
| | | | | | | |

## 5. Decision and limitations

- Per-pair differences, aggregate, variability and number of independent runs
- Examples, figure with units, alternative explanation and what the result cannot prove
- Decision, next experiment and independent rerun result
- AI assistance, assumptions it introduced, changes I accepted or rejected, checks I ran
