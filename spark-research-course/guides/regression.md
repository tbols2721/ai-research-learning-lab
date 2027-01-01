# Fit a line and measure the improvement

**Weeks 11–24 · CPU · NumPy and Matplotlib**

Can a straight line predict a noisy measurement better than a constant? Estimate the size of the improvement. Identify the source of uncertainty your estimate covers.

Use a blank file in `work/` for each first attempt. Leave `labs/regression.py` closed until you have predictions and a working version. The program generates all its data locally. Run the commands from the kit directory.

## What to write first

| Week | Exercise | Check before advancing |
|---|---|---|
| 11–12 | For x = [−1, 0, 1, 2] and y = [−1, 1, 3, 5], write a matrix X with columns x and ones. Multiply by [2, 1]. Solve for the coefficients using least squares. | Recover all four targets. Explain why subtracting targets shaped (4,) from predictions shaped (4, 1) produces 16 differences. |
| 13–14 | Set the slope and intercept to zero. Differentiate mean squared error with respect to each. Estimate each derivative by moving just that parameter up and down by 0.00001. | On these four points, the derivatives are −7 and −4. Both numerical estimates should agree within 0.00001. |
| 15–16 | Implement gradient descent and plot training loss. Compute both derivatives before updating either parameter. | With learning rate 0.1 the first update gives slope 0.7 and intercept 0.4. Check a zero rate and a deliberately excessive rate in separate runs. |
| 17–20 | Give both models the same held-out examples. Subtract the line's squared error from the constant's squared error on each row. Write a loop that resamples these differences with replacement. | For gaps [2, −1, 5], the mean reduction is 2. Show a resample that repeats one row and omits another. |
| 21–22 | Generate 2,000 points with x uniform from −2 to 2. Use y = 2x + 1 plus independent normal noise with standard deviation 0.6. Shuffle IDs and split 70/15/15. Fit a constant and a straight line on training rows only. | Verify that no ID appears in two splits. Predict the approximate error of a perfect line from the noise variance. |
| 23–24 | Keep this continuous target separate from the binary classification exercise. Plot validation residuals against predictions. Freeze the model, data split and metric before final testing. | Explain what a curve in the residuals could mean. Describe which loss you would choose if targets were binary. |

**AI practice.** Write the derivatives, shape checks, split and resampling loop yourself. Ask an assistant to find a data leak or critique your conclusion after your first run. Reproduce the calculation without AI on a different four-point example.

## Run the reference

```bash
python labs/regression.py --smoke --out runs/regression-smoke
python labs/regression.py --out runs/regression
```

The smoke run uses 25 updates and 100 resamples. Use the full run for interpretation. It uses 60 updates, a learning rate of 0.3 and 2,000 resamples. The fixed data seed is 17. Each command writes three files in its output directory. Repeating a command replaces those outputs.

- `summary.json` gives the fitted parameters, gradient error, mean squared errors and a percentile interval.
- `examples.csv` gives the ID, input, target, predictions and paired difference for every evaluated example.
- `regression.png` shows the loss, residuals and distribution of resampled means. No display is required.

**Check your work.** For residual vector r = Xθ − y, the gradient is 2Xᵀr divided by the number of rows. The reference checks it against centered differences. It compares the fitted parameters to a direct slope calculation and to NumPy least squares. It uses the training target mean for the constant.

A reference run gave slope 1.998 and intercept 1.006. Validation mean squared error was approximately 5.352 for the constant and 0.344 for the line. The mean reduction was 5.008 squared units. The 2.5th and 97.5th percentiles of the resampled means were approximately 4.475 and 5.551. Check that the mean of the last CSV column equals the difference between the reported errors.

## Final evaluation

When your plan is frozen in week 24, score the reference on its untouched test split once.

```bash
python labs/regression.py --test --out runs/regression-test
```

Report the result even if validation looked better. Resampling paired examples estimates variation across independent evaluation rows for these two fixed fitted models. It leaves out variation from retraining, changes to the data source and any selection based on validation. For the week 20 seed experiment, resample paired runs instead. Repeating the same fixed-seed command does not produce a new independent run.
