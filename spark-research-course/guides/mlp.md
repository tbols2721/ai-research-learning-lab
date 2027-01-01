# From one derivative to a trained classifier

**Goal.** Verify that a small neural network learns the function you intended. First calculate one update on paper. Then write a NumPy implementation. Finally test PyTorch against your own calculation.

**Prerequisites.** Matrix multiplication, array axes, derivatives, the chain rule, logarithms and basic Python functions. Allow two sessions for implementation and one for the experiment.

Run all commands from the kit directory. These exercises use generated data and need no downloads. Keep your attempts in a separate file. Leave the supplied programs unchanged as references.

## Session 1 • A network on paper

Each input is a point `(a, b)`. Class 1 means that the signs differ. Class 0 means that the signs match. This is the exclusive OR function, or XOR.

Draw one point in each quadrant at distance 1 from both axes. Mark the two classes. Can a single straight line separate them?

The network has two layers with trainable weights. A hidden layer maps each input into a new representation. The output layer returns two raw scores called logits. Let B be the number of examples and H the number of hidden units.

| Quantity | Shape | Calculation |
|---|---|---|
| Input X | B × 2 | One point per row |
| First weights and bias | 2 × H and H | W1 and b1 |
| Hidden values A | B × H | tanh(X @ W1 + b1) |
| Second weights and bias | H × 2 and 2 | W2 and b2 |
| Scores S | B × 2 | A @ W2 + b2 |
| Probabilities P | B × 2 | Softmax over the two scores in each row |

**Your turn.** Close your assistant. Use a single point `X = [[1, -1]]`, target class 1 and one hidden unit. Set W1 and both biases to zero. Set `W2 = [[1, -1]]`.

1. Compute the hidden value, both scores, both probabilities and the negative natural log of the correct class probability.
2. Predict which weight matrix has a zero gradient at this point. Explain why.
3. Derive the gradients below using the chain rule. Write the shape beside each result.
4. Subtract 0.1 times each gradient from the corresponding parameter. Compute the predicted class again.

### Check your derivation

For mean cross-entropy, let Y be a matrix with 1 at the correct class and 0 elsewhere. An asterisk indicates elementwise multiplication.

```text
dS  = (P - Y) / B
dW2 = A.T @ dS
db2 = sum(dS, axis=0)
dA  = dS @ W2.T
dZ  = dA * (1 - A**2)
dW1 = X.T @ dZ
db1 = sum(dZ, axis=0)
```

On the one-point example, A is zero. The scores tie and each probability is 0.5. Loss is ln(2). The derivative of the scores is `[[0.5, -0.5]]`. The second weight gradient is zero because A is zero. The second bias gradient is `[0.5, -0.5]`. The first weight gradient is `[[1], [-1]]` and the first bias gradient is `[1]`. After the update, the new hidden value is tanh(−0.3) and class 1 wins.

## Session 2 • Build and challenge your NumPy version

**Write by hand.** Implement the forward pass, the loss, the derivatives and a single gradient descent step. Use 64-bit floats. Do the one-point test before generating larger batches.

For stable log probabilities, subtract each row's largest score before exponentiation. From the shifted scores, subtract the logarithm of the row sum of exponentials. Keep the result as a column when reducing across classes. Index the correct class and average its negative log probability.

**Before running the reference**, predict the result for each test.

| Test | Required behavior |
|---|---|
| Scores are [1000, −1000], target is class 1 | Finite loss of 2000 |
| Add 500 to every score | Same loss and derivatives within rounding error |
| Duplicate every example | Same mean loss and same parameter gradients |
| Use a learning rate of zero | No change in weights or scores |
| Use a single example | Preserve the batch axis |

For a parameter w, evaluate the loss once with w increased by ε and once with w decreased by ε. Restore w. Divide the difference in losses by 2ε. Start with ε = 0.00001. Compare this estimate with the derivative from your backward pass. Use a separate loss formula such as `np.logaddexp(s0, s1) - s_target` to make the numerical check more independent.

```bash
python labs/manual_mlp.py --smoke
python labs/manual_mlp.py --smoke --lr 0
python labs/manual_mlp.py --seed 17
```

The reference checks every scalar parameter on 12 training examples. The default network has 42 parameters. Try changing ε to 0.1 and then to 0.000000000001 in a working copy. Explain the effects of approximation and rounding.

**Deliberate fault.** Remove division by B in your derivative. Predict how the error scales with batch size. Explain why testing one example can miss this fault.

**Use AI now.** Give it your written derivation and your failing numbers. Ask for one hint about which quantity to inspect. Write the fix yourself. Ask it to propose one additional test that could fail even if your derivatives pass.

## Session 3 • Compare implementations and investigate width

Write a PyTorch forward pass and training loop yourself. Use identical inputs, initial parameter values and data types. Compare raw scores, mean loss, all four parameter gradients and all four parameters after one update. Confirm each comparison before a longer run.

```bash
python labs/torch_mlp.py --device cpu --smoke
python labs/torch_mlp.py --device cuda --smoke
python labs/torch_mlp.py --device cuda --seed 17
```

Use the CUDA commands in the Spark environment. The explicit flag makes a missing GPU visible. The small matrices make this a correctness exercise. The printed columns show loss followed by accuracy.

A CPU reference run with seed 17, width 8 and 300 full-batch updates produced validation loss near 0.015. All 128 validation examples were correctly classified. If your four-update smoke test is near chance, continue to 300 updates before judging the fit. The data are deliberately easy.

**Research question.** Does adding hidden units help the network learn opposite signs? Predict the outcome for widths 1 and 8. Use an equal number of updates and the same learning rate. The scripts use independent random streams for data and initialization. Each seed generates the same train, validation and test points across both widths. Training uses 256 points. Validation uses 128. The final test uses 256.

```bash
for seed in 17 23 37; do
    for width in 1 8; do
        python labs/manual_mlp.py --seed "$seed" --hidden "$width" --steps 300
    done
done
```

Record validation loss and accuracy for each pair. Plot loss against step for both widths. Report the paired differences and range across seeds. Explain why accuracy can stop changing while loss still falls. A single tanh unit is monotonic. Think through what that implies for the geometry of its decision boundary. Width also changes parameter count and work per update.

Freeze the configuration using validation results. If you select width 8, run the following test once. Substitute your chosen width if it differs.

```bash
python labs/torch_mlp.py --device cuda --hidden 8 --seed 17 --steps 300 --test
```

**Exit check.** With AI closed, reconstruct the gradient for W1. Demonstrate one defective implementation that a one-point test misses. Explain why automatic differentiation cannot certify that you selected the correct target labels. Submit the derivation, a test log, your plot and a four-sentence conclusion that limits the claim to this dataset.
