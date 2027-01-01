# Observed CPU results

These examples came from an x86-64 CPU with Python 3.12.16, PyTorch 2.16.0+cpu and NumPy 2.3.5. Reproduce from the course root in a compatible environment. The examples provide checks for the method. The timings do not predict GB10 performance. Check the software version and split first if your results differ.

| Record | Command |
| --- | --- |
| line_cpu.json | `python3 labs/regression.py --smoke --out runs/line` writes summary.json |
| copy.json | `python3 labs/mini_lm.py --device cpu --out runs/copy.json` |
| position_cpu.json | `python3 labs/paired.py --device cpu --factor position --out runs/pos.json` |
| text_small_seed17.json | `python3 labs/text_lm.py --device cpu --size small --seed 17` |

The synthetic scaling experiment has [its own records and environment](../addons/replication/examples/cpu/). Do not optimize a model just to match a single reference number.
