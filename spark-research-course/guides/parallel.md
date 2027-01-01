# Why can two workers learn in the wrong direction?

**Plan for 60 to 90 minutes.** Run this lab after you can differentiate a mean squared error loss and explain an optimizer step. A single DGX Spark is enough. The entire lab uses CPU tensors. The default run requires no sockets, downloads or GPU resources.

## 1. Calculate the update by hand

A rank is a worker's number. A shard is its portion of the data. Both workers start with the same weight, w = 1. The prediction is w × x. Each worker averages its own squared errors. The learning rate is 0.1.

| Rank | Input x | Target y |
| --- | ---: | ---: |
| 0 | -1 | 0 |
| 0 | 1 | 0 |
| 0 | 1 | 0 |
| 1 | 2 | 3 |

Before opening the script, write the following in your research log.

1. Derive the gradient of one example, (w × x − y)².
2. Calculate all four gradients, their overall mean and the two local means.
3. Average the two local means. Predict whether this increases or decreases the weight.
4. Give each example equal influence by weighting the two means by their sample counts. Predict the new weight and the global loss.

Implement both reductions yourself in a blank Python file. Use lists and arithmetic first. Repeat with PyTorch autograd. Keep one function that evaluates the loss on all four examples.

## 2. Test different partitions

From the kit root, run the reference after you have recorded your predictions.

```bash
python labs/parallel.py
python labs/parallel.py --split 2
python labs/parallel.py --split 1
```

The option sets the number of examples on rank 0. All four examples and their order stay fixed. Compare the changes from one partition to the next.

**Expected default result.** The four derivatives are 2, 2, 2 and −4. The local means are 2 and −4. Equal rank weights give −1. Each example on rank 0 gets 1/6 of the total weight. The single example on rank 1 gets 1/2. The full batch gives each example 1/4.

| Method | Gradient | Weight after one step | Full loss after one step |
| --- | ---: | ---: | ---: |
| Full batch | +0.5 | 0.95 | 0.979375 |
| Equal ranks | −1 | 1.10 | 1.067500 |
| Equal examples | +0.5 | 0.95 | 0.979375 |

For local mean gradients g0 and g1 and positive counts n0 and n1, use (n0 × g0 + n1 × g1) / (n0 + n1). When the sizes match, the two weighting rules agree. They also agree if the local gradients are identical. For the 1 + 3 split, equal rank weighting produces a lower loss in this one step. Explain why a lower loss alone cannot establish that two training algorithms are equivalent.

## 3. Run two CPU workers

Start with two local Python processes and pipes. Each worker sees a different part of the data. A parent process sums the gradients and counts, then returns the totals to both workers. A numerical derivative checks their common update. This demonstrates communication on one machine. It uses only the Python standard library.

```bash
python3 labs/workers.py --split 3
python3 labs/workers.py --split 2
python3 labs/workers.py --split 1
```

### Optional Gloo comparison

Use this command on a Linux host or container with PyTorch Gloo support and a working local loopback interface. It starts two local CPU workers. No external service is required.

```bash
GLOO_SOCKET_IFNAME=lo torchrun --standalone --local-addr=127.0.0.1 --nproc-per-node=2 labs/parallel.py --gloo
```

If the shell cannot locate torchrun, use `python -m torch.distributed.run` in its place. If local sockets or interface discovery are disabled, continue with the single-process run.

Read the code after your own attempt. Each worker computes only its local contribution before communication. It packs three numbers into a tensor. The SUM operation makes the totals available to both workers. Both workers then check their answer against the tiny full batch, included here for testing. Only rank 0 prints the comparison. This exercise demonstrates a collective operation. It does not measure GPU scaling or cluster performance.

## 4. Transfer the idea to language modeling

Create a new example with two sequences on each worker. Give rank 0 six valid prediction targets and rank 1 two. Mask the padding. Repeat the full-batch and worker calculations with per-token loss. Use the number of valid targets in each denominator. Check that adding only padding leaves the result unchanged. If one rank has zero valid targets, contribute a zero sum and count. Skip the update if the global count is zero.

**AI use.** After the first implementation, ask an assistant to propose a counterexample that would pass an equal-size test but fail under unequal counts. Predict the failure and write the test yourself.

**Pass when** you can reproduce the results for all three partitions to within 1e-12 using double precision, derive the formula without assistance and demonstrate a padding test. Save your commands, output and an explanation of what this lab cannot establish about a real cluster.

[PyTorch launch documentation](https://docs.pytorch.org/docs/stable/elastic/run.html) · [Collective operations](https://docs.pytorch.org/docs/stable/distributed.html#collective-functions)
