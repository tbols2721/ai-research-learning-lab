# Weeks 29–32 | Can you restart a training run?

Your last checkpoint is from update 10. You need to resume training on
update 11. A plausible loss on the next batch is weak evidence of recovery.
Find a case where that loss is identical and the next set of weights is wrong.

Use Python 3.10 or newer, NumPy and the course PyTorch environment. The
examples use 27 synthetic records. They need no download or saved model.
Run the commands below from the root of the extracted course.

## First pass | Work independently

Create `work/my_replay.py`. Keep the reference closed until you have written
a prediction and one test for each task. Use documentation for syntax.

### Week 29 | Compare a single update

Start with a single number. Let the prediction be `w*x` and the loss be
`(w*x - y)**2`. Take `x = 2`, `y = 3`, `w = 1` and learning rate `0.05`.
Compute the loss, derivative and new weight before you run any code.
Your checks should give 1, −4 and 1.2 in that order.

Now build a two-layer network with three hidden units. Use five examples
per batch. Give inputs shape `(5, 2)` and targets shape `(5, 1)`. Keep the
same initial parameters and data for NumPy and PyTorch.

| Quantity | Operation | Shape |
|---|---|---|
| Hidden output | `h = tanh(x @ w + b)` | 5 × 3 |
| Prediction | `p = h @ v + c` | 5 × 1 |
| Loss | Mean of all squared errors | Scalar |
| Output derivative | `dp = 2 * (p - y) / p.size` in NumPy | 5 × 1 |
| Hidden preactivation derivative | `dz = (dp @ v.T) * (1 - h**2)` | 5 × 3 |

Derive the gradients of `w`, `b`, `v` and `c` on paper. Count the scalar
parameters. Estimate each derivative independently with a centered
difference and step size 0.00001. Use 64-bit floats. Introduce an error
by dropping the divisor in `dp`. Explain the resulting factor of five.

### Week 30 | Check your data order

Use a random permutation to visit all 27 training records. Use a batch
size of five. Record the example IDs in each batch. Keep the last two
examples. An epoch consists of six updates. With a fixed model, compute
each batch loss and the full-epoch loss. Compare the weighted mean with
the mean of the six batch means. Explain why they can differ.

Add a small random perturbation to each batch of inputs. Use a single CPU
random generator for permutations and perturbations. If you repeat the
whole run with the same seed, the same examples must get the same noise.

### Week 31 | Trace momentum

Use stochastic gradient descent (SGD), a learning rate of 0.05 and
momentum of 0.8. Set weight decay and dampening to zero. For this exercise
the velocity starts at zero. Each step follows these rules.

```text
velocity = 0.8 * velocity + gradient
weight   = weight - 0.05 * velocity
```

Continue the scalar example. With the same input and target, the second
gradient is −2.4. Compute the second weight with and without the previous
velocity. Check your answers against 1.48 and 1.32. Which weight would you
get if you restored only the model?

### Week 32 | Interrupt training

1. Train for 20 updates on the CPU. Save the example IDs, noise, loss before
   each update and weights after each update.
2. Start again from the same seed. Stop after update 10. At this point you
   have used 20 rows of the second permutation. The next batch uses
   `order[20:25]`. Save parameters, optimizer state, step, permutation,
   cursor and random generator state.
3. Create fresh model and optimizer objects. Load the saved states and
   continue to update 20. Compare the two histories in order. Report the
   first difference if you find one.
4. Repeat step 3 with a fresh optimizer and no restored momentum. Predict
   the first field that changes. Record its update number.

For this small example, the reference saves a binary checkpoint in memory
and reloads it into fresh objects. As a follow-up, save your own checkpoint
to disk, exit Python, and test the restart in a second process. A larger
job can also need a learning-rate scheduler, a precision scaler, state for
other random generators and a description of the dataset version.

## Second pass | Run the reference

Use the first command if you only have NumPy. The second requires PyTorch.
The last command runs all CPU checks and adds a separate GPU comparison on
the Spark. It exits with an error if CUDA is unavailable.

```bash
python3 addons/recovery/replay.py --numpy-only
python3 addons/recovery/replay.py
python3 addons/recovery/replay.py --device cuda
```

| Check | Expected observation |
|---|---|
| Manual derivatives | 13 values. Initial NumPy loss near 0.91668662. Maximum absolute derivative error below 1e-7. |
| One update | Loss, gradients and updated parameters agree within relative tolerance 1e-8 and absolute tolerance 1e-10. |
| CPU checkpoint | Example IDs, noise, pre-update losses and post-update weights match exactly across all 20 steps in the same environment. |
| Deliberately missing momentum | Loss before update 11 is still identical. Weights after update 11 differ. A pass means the test caught the defect. |
| Optional CUDA run | A separate float64 update agrees with the NumPy calculation within tolerance. This check does not measure speed or verify GPU restart behavior. |

## AI boundary and exit test

Write the gradient, training step, sampler and state restoration yourself.
Afterward, ask AI to propose one missing checkpoint field and a test
that would expose its absence. Make a prediction before trying the test.
Keep the original comparison intact. You can delegate log formatting.

Close the reference. Remove the cursor or generator state in a copy of
your own program. Explain why the first failure differs from the momentum
case. Save the command, software versions, first mismatching field, update
number and your diagnosis in your lab notes.
