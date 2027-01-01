# The first month

One row is a study session. A full week is 12 hours. Split each session in half if you prefer. Finish the current check before you start the next week. In a terminal, run `python3 study.py --read`. To read this file one screen at a time, run `less guides/month_one.md` if less is installed. Press Space for the next screen, b for the preceding screen and q to leave.

Use [the foundations guide](foundations.md) alongside this plan. Work only in the copy you extracted. Put every change you intend to keep in a local Git repository or a dated backup. Keep solutions closed until you make your first attempt.

## Week 1. Make a number mean something

| Time | Activity | Check |
|---|---|---|
| 2 h | Read the week 1 assignment with `python3 study.py 1` for the first hour. In the next hour, trace the area example. Label the input names, the intermediate result and the return value. | Draw how the two arguments reach the function and how the caller receives a number. |
| 2 h | Learn precedence, fractions and units. Convert 90 minutes to hours. Calculate 6 times 25 minutes and 2.5 hours times 60. | Explain why integer division loses information. Compare 75 / 60 with 75 // 60. |
| 2 h | Write hours from a blank file. Test zero runs, one 45-minute run and two 75-minute runs. Put the finished version in work/foundations.py. | Predict the return type. Call the result from another expression. |
| 2 h | Calculate (2 - 5) squared and (5 - 2) squared. Try a fractional target. Write squared_error. Use ** for exponentiation. | Explain why a negative error does not give a negative squared error. |
| 2 h | Run `python3 check.py 1`. If it fails, reproduce the smallest error. Tell an AI tutor your prediction and ask it to explain only the error message. | Add a case the checker did not supply. Explain the cause before accepting a hint. |
| 2 h | Rebuild both functions after a break. Extend hours to handle a list of run durations on paper. Leave the original signature unchanged. | Explain why a function that prints a number can still give its caller None. Record the result in a log. |

## Week 2. Turn counting into a statistic

| Time | Activity | Check |
|---|---|---|
| 2 h | Convert 3 out of 8 into a decimal and a percentage. Read comparison operators. | What is the difference between > and >= at the threshold? |
| 2 h | Trace a loop on [5, 3, 5, 1]. Record the counter after each visit at threshold 5. | Expect counters [1, 1, 2, 2]. |
| 2 h | Write count_at_least. Build a tiny table for all scores passing, no scores passing and an empty list. | An empty input produces zero counts. |
| 2 h | Trace a running total and a count. Write mean without using sum. | For [2, 5, 8] expect 5. For [2, 2, 7] expect 11/3. |
| 2 h | Decide how to handle no observations. Raise ValueError. Use a try block and catch only the expected exception. | Run `python3 check.py 2`. Ask an AI tutor for a counterexample only after your own tests. |
| 2 h | Rebuild a fresh function that calculates the fraction of scores below a threshold. | Explain the difference between an empty set of scores and a set of zero scores. |

## Week 3. Compare a model with reality

| Time | Activity | Check |
|---|---|---|
| 2 h | Draw columns for prediction, target, difference and squared difference. Use predictions [1, 4] and targets [2, 2]. | The two squared errors are 1 and 4. |
| 2 h | Study indexing and zip. Pair lists of unequal lengths. | Which value disappears? Why is this dangerous when scoring a model? |
| 2 h | Implement mse with the functions you wrote earlier. Validate counts before pairing. | Equal nonempty lists produce zero loss. The example above gives 2.5. |
| 2 h | Replace one prediction at a time. Derive the effects of doubling every error and adding an identical constant to predictions and targets. | The first multiplies loss by four. The second leaves it unchanged. |
| 2 h | Run `python3 check.py 3`. Compare your code with the reference after you have tested it. | If the implementations differ, write one new input that might distinguish them. |
| 2 h | Write mean absolute error without AI. Compare it with mean squared error on [0, 0, 9] against three zeros. | Expect 3 and 27 respectively. State the units for each. |

## Week 4. Make a test earn your trust

| Time | Activity | Check |
|---|---|---|
| 2 h | Read an exception from the bottom line up to the first relevant line in your own file. Distinguish a wrong return value from a crash. | Explain one traceback aloud without copying it to an assistant. |
| 2 h | Write test_mse with the supplied function argument. Use assert for known values and catch ValueError for invalid inputs. | Check perfect predictions, mixed errors, empty lists and unequal lists. |
| 2 h | Deliberately divide by the wrong number in a scratch copy. | Record the first test that failed. Restore the correct version. |
| 2 h | Run `python3 check.py 4`. The checker passes broken functions into your tests. | A test must detect each planted fault. Explain one broken version that perfect predictions alone would miss. |
| 2 h | Create a local commit or a dated backup. Keep test inputs separate from the implementation. | Open the saved version in a new folder and rerun the check. |
| 2 h | Close AI. Spend 25 minutes rebuilding MSE with input checks. Use the rest of the session to defend your work, assess gaps and repeat any missed skill. | Use templates/review.md. Record one new example and one reason this loss might be a poor metric. |

## First local Git snapshot

From the course root, check whether you already have a repository with `git status`. If Git reports that this is outside a repository, initialize one here with `git init`. These examples save only selected study files on your machine.

```bash
git add work/foundations.py work/runs.csv check.py
git diff --cached
git commit -m "Test paired predictions and reject invalid input"
git log -1 --oneline
```

For a clean run of the committed checks, use a new directory. Do this after staging the files above and making the commit.

```bash
review_dir=$(mktemp -d)
git archive HEAD | tar -x -C "$review_dir"
(cd "$review_dir" && python3 check.py 4)
```

If Git is unavailable, use a dated copy. The purpose is to show that the test works independently of files you forgot to save. No remote upload is needed.
