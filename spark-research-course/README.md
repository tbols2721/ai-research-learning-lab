# Research engineering on a DGX Spark

Start with Python 3.10 or newer on Linux. Your first ten checks use only the standard library. Leave your existing inference project alone. Use a separate checkout. Run every command from the directory that contains this README. The reader covers each weekly assignment and records progress on this machine.

## Start here

Follow [the first month, session by session](guides/month_one.md).

```bash
python3 --version
python3 study.py 1
python3 study.py --read
```

In the reader, press Enter to advance, p to go back, l to switch between the week and the module lab, a number to jump, d to mark done, u to reopen and q to quit. This saves progress in work/progress.json. Set NO_COLOR=1 to suppress green text. The noninteractive equivalents are `python3 study.py --map`, `python3 study.py 1 --done` and `python3 study.py 1 --undo`.

1. Read the first section of [the beginner guide](guides/foundations.md). Compute the answers on paper.
2. Open work/foundations.py in a text editor. Implement the two week 1 functions. Save the file.
3. Run `python3 check.py 1`. The starter deliberately has missing bodies. A message that a function is unfinished means it is your turn to code.
4. Investigate errors, add your own new input and explain your answer. Only then check the reference in solutions/. The checks test selected behaviors. The module assessment shown by the reader also requires explanation and independent work.
5. Record a dated note. Store each later assignment you create in work/. Preserve one clean copy of the references. Store your figures and results in runs/. The course assumes 12 hours a week. Split each week in two at six hours or spend longer until the check passes.

## Find your exercises

From the course root, use `python3 study.py 37 --lab` to open the full worked exercise for that module. Replace 37 with the week you are studying. In the interactive reader, l toggles between the week and its lab. Read the prediction before reviewing the arithmetic. Keep your own log with [the weekly template](templates/weekly.md).

| Week | Where to work | First check or guide |
| --- | --- | --- |
| 1-10 | work/foundations.py | `python3 check.py 1` |
| 11-28 | addons/num/student.py | `python3 addons/num/check.py 11` and [guide](addons/num/README.md) |
| 29-32 | work/ and the [training lab](guides/mlp.md) | [Replay a checkpoint](addons/recovery/README.md) |
| 33-36 and 45-48 | addons/language/work.py | `python3 addons/language/check.py 33` and [guide](addons/language/README.md) |
| 37-40 | labs/attention_lab.py and work/ | `python3 labs/attention_lab.py` and [copy task](guides/mini_lm.md) |
| 41-44 | work/ and labs/paired.py | [Paired comparisons](guides/paired.md) |
| 49-56 | work/ | [C++ and CUDA](guides/axpy.md) and [GPU measurement](guides/gpu_bench.md) |
| 57-60 | addons/serving/practice.py | [KV cache](guides/cache.md) and [streaming](addons/serving/README.md) |
| 61-64 | work/ | [Gradient aggregation](guides/parallel.md) and [restart](addons/recovery/README.md) |
| 65-68 | work/scale_attention.py | [Reproduce the scaling argument](addons/replication/README.md) |
| 69-72 | work/ and a clean project repository | [Research plan](templates/experiment.md) and [baseline](guides/paired.md) |

Change the week number for your current check. These starter tasks are intentionally incomplete. The checkers cover a subset of each assignment. The other modules ask you to write your own files first. Use the reference demos for comparison after your attempt. Week 16 uses the PyTorch notebook. If you have only NumPy, do its loss calculation in NumPy first and return to the PyTorch version in week 29.

## Run on Spark

Before the first container, run these commands on the Spark. You need an NVIDIA-compatible Docker runtime, a suitable driver and room for the image. NVIDIA's [DGX Spark playbook](https://build.nvidia.com/spark/unsloth/instructions) uses this PyTorch image. Check compatibility with your installed driver and Spark OS. CUDA 13.0 or later is the playbook starting point. The displayed CUDA version in nvidia-smi describes driver capability.

```bash
uname -m
nvidia-smi
free -h
df -h .
docker ps
docker pull nvcr.io/nvidia/pytorch:25.11-py3
docker image inspect nvcr.io/nvidia/pytorch:25.11-py3 --format '{{json .RepoDigests}}'
bash spark.sh python labs/preflight.py
```

The preflight should identify the GPU and print PASS. For repeated work, run `bash spark.sh` to enter a disposable shell, use the `python` commands below, and type `exit` to leave. To run just one command from the host, prefix it with `bash spark.sh`. This mounts only the kit directory as /lab, runs under your user ID and preserves files you write in that directory. It does not start, stop or modify your existing inference service. The image must be downloaded once. The labs use generated local data and text from the included guides.

When a different compatible PyTorch image has already been validated on your Spark, set SPARK_IMAGE to its tag or digest before running. Record it in your experiment log. Do not install x86 wheels on the ARM host. If a module is missing, use a compatible image or a separate Python environment. Keep model directories and credentials outside this folder.

**Memory and timing.** GB10 shares memory with the system. Check free -h and other workloads. A missing GPU memory total in nvidia-smi can be normal. For reliable results use an idle machine. Defer benchmarks when vLLM or another job occupies it. Start with the smoke settings, increase one parameter at a time and stop at the first out-of-memory error. Reduce batch size or sequence length. Do not stop unrelated processes.

## Check the course installation

From the host and after the image passes the preflight, run `bash spark.sh python3 verify.py --device cuda`. From a separate CPU environment with all dependencies, run `python3 verify.py --device cpu`. This exercises the references with temporary output files. The first ten weeks require neither this command nor a container. It does not grade your work or access a live model. Build the optional CUDA kernel separately in week 53.

The CPU reference runs and a two-process local pipe exercise were tested on Linux x86-64. Actual GB10 execution, CUDA compilation and a live inference server remain machine-specific checks. Gloo could not start in the development environment. Use `python3 labs/workers.py` for the portable two-worker exercise.

## Reference runs

Use the corresponding guide first. A smoke run is a small test that checks execution. It cannot establish model quality. Paths beginning with work/ in the syllabus describe your own assignments, except the starter and CSV already supplied. Reference labs use explicit names under labs/. The test split is for final evaluation after choosing the method. Retain raw results under distinct names to avoid accidental replacement.

```bash
python labs/regression.py --smoke --out runs/regression-smoke
python labs/manual_mlp.py --smoke
python labs/torch_mlp.py --device cuda --smoke
python labs/mini_lm.py --device cuda --smoke
python labs/text_lm.py --device cuda --size smoke
python labs/gpu_bench.py --device cuda --smoke
python labs/cache.py --device cuda
python labs/parallel.py
```

The first two and last commands run on CPU. For CPU practice, replace `--device cuda` with `--device cpu`. Each lab with a device flag also supports `--device auto`. For formal measurements, select CUDA explicitly to prevent a silent CPU fallback. The optional two-process Gloo exercise is in guides/parallel.md. The C++17 and CUDA builds are in guides/axpy.md.

## Other machines and the notebook

Use an isolated CPU environment on a standard x86-64 Linux computer with Python 3.10-3.12 if the Spark is busy. This is a separate path from the Spark container. These commands need internet during installation.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'numpy>=1.26' 'matplotlib>=3.8' jupyterlab
python -m pip install 'torch>=2.6' --index-url https://download.pytorch.org/whl/cpu
python labs/preflight.py --cpu
jupyter lab notebooks/Reviewing_ML_Code.ipynb
```

The notebook includes no saved outputs. For the exercises work in a copy, and pause at each prediction. Use the notebook in an existing local Jupyter environment with NumPy, Matplotlib and PyTorch if you prefer. You can practice the same operations in a Python file using the Spark container without starting a notebook server.

## Contents

- guides/ covers the reference labs. Read the exercise before the solution.
- templates/ contains an experiment record and assessment rubric.
- curriculum.json feeds the terminal reader and contains all 72 assignments.
- work/ is for your attempts and progress. solutions/ contains the first ten reference answers.
- labs/ contains runnable reference experiments. notebooks/ contains the earlier review notebook.
- The reader and guides have the weekly plan, linked reading, lab index and pass criteria. The optional PDF edition is not distributed.

For the optional real-text extension in weeks 40-44, read guides/text_lm.md. The model trains from scratch on six local guides and evaluates on two others.

The kit contains no trained weights, private data or API keys. The optional vLLM experiment uses a service you already control. Only addons/serving/stream.py with an explicit --live model argument sends local requests. Its default examples are synthetic.
