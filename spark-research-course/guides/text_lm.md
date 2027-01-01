# From a copy task to real text

**Optional extension for weeks 40-44.** Reserve one of your model research sessions. Can a byte-level Transformer beat an estimate based on character frequency alone? Record your prediction first. Run all commands from the kit directory.

The reference program reads six of the supplied Markdown guides as training documents. It holds out two others, cache.md and mini_lm.md, for validation. No network access or model download is needed. Check the SHA-256 values in the JSON before comparing results. The code checks for exact duplicate documents. It cannot detect shared phrases or related topics. This small corpus is suitable for a learning exercise. Reporting results about general language performance would require broader data and an untouched test set.

## By hand

1. Encode a short string as UTF-8 bytes. Show the 256 possible byte values. For a four-byte sequence, make the three input bytes and their three next-byte targets.
2. Count training bytes with a simple loop. Give each possible byte a starting count of one. Normalize the counts to build a frequency baseline. A uniform model pays 8 bits per byte. Explain this with log base 2.
3. Write your own loader that selects one file and returns a contiguous window plus its shifted target without crossing file boundaries. For the reference sampling rule, each file has equal probability, regardless of length. Explain how that weights bytes from short files.
4. Draw the transformations from [batch, time, width] through four attention heads and back. Implement one block before opening the supplied file. In a test, change only future bytes. Check that earlier logits stay fixed.

## Reference runs

```bash
python labs/text_lm.py --device cpu --size smoke
python labs/text_lm.py --device cuda --size small --seed 17
python labs/text_lm.py --device cuda --size small --seed 23
python labs/text_lm.py --device cuda --size small --seed 37
```

The smoke option runs four steps and verifies execution. The small model uses 128 positions, width 128, three decoder blocks, four heads and batch size eight. The optional medium preset uses 256 positions, width 256, four blocks and batch size 16. Run it only after checking headroom. Altering the preset changes several factors at once. Comparing these presets cannot isolate a width effect.

Each run prints validation bits per byte, where smaller is better. Read the JSON under runs/. The validation estimate averages 32 seeded windows from the two held-out guides. Windows may overlap. They are not 32 independent documents. The training timer includes data sampling, transfers, clipping and optimizer initialization on the first step. Use it only as a rough whole-run duration. The peak CUDA statistic covers PyTorch tensor allocation and excludes other consumers of shared memory.

Use a unique --out path if repeating a run with the same preset and seed. No checkpoint is retained. To practice recovery, make a working copy in labs/ and implement a checkpoint with model state, optimizer state, step and the window generator state. Verify five more CPU updates against an uninterrupted run.

## Extension with your own data

Build a separate manifest of public-domain or self-authored UTF-8 documents with provenance. Work locally. Exclude private logs and credentials. Partition by document family before sampling. Keep the evaluation population fixed across conditions. Implement one new factor, such as attention scaling, using the same initial weights, training bytes and evaluation windows. Ask AI to review only the diff for confounds. Verify its concerns yourself. Save a paragraph explaining whether any gain survives the frequency baseline.
