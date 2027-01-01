# NumPy practice | Weeks 11–28

Run commands from the course root in an environment with Python 3.10+ and NumPy. These small checks run on the CPU, including on the Spark. Plan 45–90 minutes each week for the coding check, plus your derivation and review.

```bash
python3 addons/num/check.py 11
```

1. Expect **TODO** on the first run. Open `addons/num/student.py`. The text inside each function gives the input and output rules.
2. Work the week's example on paper. Write your expected value, units and array shapes. Replace that function's `raise NotImplementedError` line with your own code. Leave the name and arguments intact.
3. Run the check again. Change 11 to the current week. **CHECK** means a case failed. Reduce the failure to one small example. **PASS** covers the cases in the checker. Add one new test of your own. Keep a copy of the failed version and explain why it failed.
4. After your attempt, inspect the same function in `addons/num/reference.py`. Cover it and solve a new example the next day. Weeks 16, 22 and 28 reuse earlier functions.

Run the following to see reference output for a week, all reference results or all of your own answers, respectively.

```bash
python3 addons/num/check.py 11 --demo
python3 addons/num/check.py --demo
python3 addons/num/check.py
```

**Learning mode.** Disable code completion. Use documentation for syntax. Ask AI to quiz you on an axis, sign, shape or assumption. Request one hint after you make a prediction. Do the derivation, implementation and first debugging attempt yourself.

**Production mode.** Once you can rebuild the operation and explain a failure, let AI add input variations or automate a parameter sweep. Keep your original test independent. Inspect any proposed changes to the data split, metric denominator, randomization or comparison tolerance.

## Weeks 11–12 | Match each prediction to its target

- **11 · paired_mse.** Subtract a row of two targets `[0,4]` from a column of predictions `[[0],[4]]` on paper. NumPy broadcasts the arrays into a 2 × 2 grid. Square and average all four entries. Then pair by index and repeat. Why do perfect predictions now give a different answer? Check the shapes before flattening.
- **12 · least_line.** For x = −1, 0, 1, 2 and y = −1, 1, 3, 5, write the rows `[x,1]`. The two weights are slope and intercept. Solve using two points. If all x values are 1 and all targets are 6, find two different lines that fit. Rank counts independent columns here. A rank of one leaves the two weights underdetermined.

## Weeks 13–16 | Follow a gradient

- **13 · slope.** For f(w) = (w − 3)², compute f(1.1) and f(0.9). Divide their difference by 0.2. Repeat for a cubic and vary the spacing. Explain why the slope changes slightly.
- **14 · line_grad.** Write r = wx + b − y. The derivative of r² with respect to r is 2r. Follow the two paths from r back to w and b. Average the contributions across examples. Verify a point away from the optimum.
- **15 · descend.** Start at w = 1 with the function from week 13. Subtract the learning rate times the slope. Predict the first update for rates 0.1, 0.5 and 1.1. With the largest rate, track the distance from 3 for four updates.
- **16 · loss_grad.** Pair predictions `[1,4]` and targets `[2,2]`. Compute each derivative with respect to its prediction. Duplicate the batch. What stays fixed? Which individual derivatives halve? Repeat with predictions stored as a column.

## Weeks 17–20 | Judge the strength of evidence

- **17 · alarm_rates.** Draw a table for 100 events. Ten events are real. The system detects eight and raises nine false alarms. For precision, divide true alarms by all alarms. For recall, divide true alarms by all real events. Which rate is undefined when there are no alarms?
- **18 · trial_means.** A coin lands heads with probability p = 0.4. A binomial draw counts heads in n tosses. Divide by n for the fraction. For n = 10, 100 and 1,000 compare the spread of 1,000 fractions to √(p(1−p)/n). Repeat with a different seed.
- **19 · nll.** A model assigns probabilities 0.8, 0.5 and 0.2 to three correct labels. Multiply them and take the negative natural log. Divide by three. Compare with averaging the negative log of each term. A model that assigns zero to a true label incurs infinite loss.
- **20 · paired_interval.** Compare scores from the same 30 tasks under A and B. First let B improve every score by 0.03. Every bootstrap draw should recover this gain. Next, vary the gains. Sample whole task pairs with replacement. Average each sample and sort the means. Read the central 95% of that distribution. This exercise assumes independent task pairs. It cannot establish how much training seeds vary.

## Weeks 21–24 | Protect the evaluation

- **21 · split_scale.** In a shuffled list of 20 IDs, mark the first 14 for training, the next 3 for validation and the last 3 for testing. The feature scale is (value − training mean) / training standard deviation. Increase a test feature by one million. Predict which training entries may change.
- **22 · fit_line.** Use the week 12 points. Start both weights at zero and compute the first gradient by hand. Use rate 0.1. Update the slope and intercept together. Check the result after 250 steps against least squares.
- **23 · binary_loss.** A logit z is a score before conversion to probability. At z = 0, predict the loss for either label. Use log(1 + exp(z)) − yz for a single label y in {0,1}. The derivative with respect to z is sigmoid(z) − y. Evaluate log(1 + exp(z)) with `np.logaddexp(0, z)`. Express sigmoid using the same operation at −z so an extreme score stays safe.
- **24 · choose_threshold.** Try thresholds 0.7, 0.3 and 0.5 for validation probabilities `[0.4,0.5,0.9]` and labels `[0,1,1]`. Tabulate predictions and count correct labels. Set the tie rule before you look. Freeze your choice. Evaluate once on separate test data in your project.

## Weeks 25–28 | Build and test a small network

- **25 · forward.** Draw four examples, two input features, five hidden units and two output classes. Compute the shapes of W1, b1, W2 and b2. Count all 27 parameters. The first layer applies tanh after the weighted sum and bias. The second produces raw scores.
- **26 · softmax_ce.** For two identical scores, predict each probability and the loss. Subtract each row's maximum before taking exponentials. Compute the log probabilities directly from the shifted scores and the log of the exponential sum. For the logit gradient, subtract one at each true class and divide by the number of examples. Preserve the original probabilities for the return value.
- **27 · backward.** For one linear map Y = XW + b, the incoming derivative G gives a weight derivative XᵀG and an input derivative GWᵀ. Sum over examples for the bias. Through tanh, multiply by 1 − hidden². Work backward from the output. The checker perturbs all 27 scalars separately and compares your derivatives against those changes.
- **28 · step.** XOR labels opposite signs as class 1 and matching signs as class 0. Predict how many of its four corners a straight line can classify. Apply one update with new arrays. The checker compares that step to numerical gradients, then repeats to 400 updates. Classifying the training corners demonstrates that the code can fit this tiny set. It gives no estimate of accuracy on unseen data.

**Exit exercise.** Disable AI. Rebuild weeks 25–28 on a blank page. Change hidden width from five to seven and give the shape of every gradient before running. Introduce an extra division by batch size. Show where the derivative check fails. Save one command, one measured error, your explanation and a remaining limitation.
