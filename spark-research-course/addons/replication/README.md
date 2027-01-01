# Weeks 65–68 | Why divide by the square root of the head width?

Reproduce one mathematical argument from [Vaswani et al., section 3.2.1, footnote 4](https://arxiv.org/pdf/1706.03762#page=4). This tests how scaling affects attention scores before training. It cannot tell you whether a trained language model will improve.

## Week 65 | Write a prediction

Read the paper. Close it. Use a pencil to fill in the missing steps below before reading the code. Write your own test plan in a copy of `templates/experiment.md`.

Let the head width be **d**. A query **q** and a key **k** each contain d independent standard normal entries. The two vectors are also independent. The raw score is the sum of the d products qᵢkᵢ.

1. Each product has mean zero. Its second moment is E[qᵢ²] E[kᵢ²] = 1, so its variance is 1.
2. Different products are independent. Add their variances. The raw score has variance d and standard deviation √d.
3. Dividing a score by √d divides its variance by d. The scaled score has standard deviation 1.
4. For d = 128, predict the raw and scaled standard deviations. Predict which version will generally place more probability on the highest-scoring key.

A possible decision rule for this synthetic demonstration is to investigate any width where the five-seed mean scaled standard deviation differs from 1 by over 5%. This is a practical diagnostic. A finite random sample can miss that band even when the derivation holds. Check assumptions and code before interpreting an unexpected result.

## Week 66 | Build your own experiment first

Write `work/scale_attention.py` before opening the reference. Start with q = [1, 2] and keys [1, 0], [0, 1]. Check that the raw scores are [1, 2] and the scaled scores are [1/√2, 2/√2]. Subtract the maximum in each row before taking exponentials.

- For each width 8, 32, 128 and 512, use seeds 11, 23, 37, 53 and 71. Each query gets 64 new keys. All keys are visible. No mask or learned projection is used.
- Draw 256 queries in chunks of 16. In each chunk, generate all queries first, then all keys, using float64. To match the reference, initialize NumPy with `np.random.default_rng([seed, width])` once for each pair of seed and width.
- Compute the raw scores once and scale those exact scores. Compare the first row against 64 scalar dot products using `math.fsum`. Verify that each probability row sums to one within 1e-12.
- For each seed and condition, compute the standard deviation of the 16,384 pooled scores with `ddof=0`. Scores within one row share the same query. Treat seeds as replicates when describing the spread across runs.
- For each query row, compute entropy as −Σ p log(p) in nats using natural logs and record the largest probability. Average each metric across the 256 rows. Uniform weights would give entropy ln(64) ≈ 4.159 nats and peak probability 1/64.

## Week 67 | Break an assumption

In the negative control, repeat the first eight entries of every query and key **r = d/8** times. Every coordinate still has variance 1. Entries now repeat within each vector. The score is r times an eight-dimensional dot product, with variance 8r². After scaling, the standard deviation is √(8r²/d) = √(d/8).

At width 8 the control must equal the original. At width 512 the prediction is 8. Explain why counting dimensions alone is insufficient. Compare entropy and peak probability on the independent draws. Stable score variance does not require identical entropy at every width.

## Week 68 | Compare and reproduce

Use Python 3.10+, NumPy and Matplotlib. From the course root, run the CPU reference on any supported machine, including the Spark. Choose a fresh output directory for each run.

```bash
python3 addons/replication/run.py --out runs/scaling
python3 addons/replication/plot.py runs/scaling/records.csv
```

To use the course container, prepend `bash spark.sh` to both commands. The experiment itself still uses the CPU. Each run writes 80 summaries to `records.csv` and versions to `environment.json`. The plot command reads only the CSV and writes `scaling.png` next to it. The column `raw_dot_max_abs_error` compares the first raw score row to the scalar implementation. Its value is shared by the two transforms of that draw.

An actual CPU run is in `addons/replication/examples/cpu/`. Rebuild that figure without resampling using the following command.

```bash
python3 addons/replication/plot.py addons/replication/examples/cpu/records.csv --out runs/example.png
```

Compare values using tolerances across systems. The bundled example is from an x86-64 CPU. It provides a numerical comparison only. Leave it intact when you rerun the code on ARM.

**Deliverable.** Submit your prediction, formulas, CPU comparison, per-seed records, figure and a two-page report. Explain one mismatch and one limitation. Ask a peer to regenerate the figure in a fresh directory.

**AI boundary.** Do the derivation, write a loop, choose controls and interpret the result independently. Once your implementation runs, ask a model to identify a dependence you might have overlooked or to review plot labels. Check its answer against the paper and the saved records. Defend your conclusion for five minutes without AI.
