# Weeks 1 to 10 on your DGX Spark

Start in the folder containing `check.py`. You need only Python 3.10 or newer and a text editor. All ten weeks use the CPU. You can leave your model server alone.

## Your first 30 minutes

1. Open a terminal in the kit folder. Type `python3 --version` and press Enter. Check that the version is at least 3.10.
2. Type `python3 check.py 1`. The checker points you to an unfinished function. This is the expected first result.
3. Open `work/foundations.py` in your editor. If you have Nano, type `nano work/foundations.py`. Find the example named `area`.
4. Predict `area(4, 3)` on paper. Type the following command in the terminal. It imports a function and displays the result.

```bash
python3 -c "from work.foundations import area; print(area(4, 3))"
```

You should see `12`. The example in the file does three things.

```python
def area(width, height):
    result = width * height
    return result
```

- The first line names a calculation and its inputs. The two values 4 and 3 take the names `width` and `height`.
- Four spaces indent the next two lines. The first indented line multiplies the inputs and gives the result a name.
- The final line returns the number to the caller. The outer `print` in the terminal command displays it. You can also use a returned value in another calculation.

Now write the first function yourself. Find `def hours(runs, minutes)`. Keep the line beginning with `def` and the instructions in triple quotes. Replace the entire line containing `raise NotImplementedError("hours")` with your calculation. Indent each new line by four spaces. Think about the units. Three runs at 25 minutes give 75 minutes. How many hours is that?

Save the file. In Nano, press Ctrl+O, Enter, then Ctrl+X. Run `python3 check.py 1` again. Continue with `squared_error`. Leave future weeks untouched. Reopen the file whenever you want to change a line.

## How to practice

For each week, work out an example on paper. Write the code in `work/foundations.py` without an AI completion. Save and run `python3 check.py 2` for week 2. Substitute the current week number thereafter. To inspect the result of one call, adapt the example above. For instance, use the following after finishing week 3.

```bash
python3 -c "from work.foundations import mse; print(mse([1, 4], [2, 2]))"
```

A check reports the first problem it finds. Read that message. Try one change. If you need help, ask a tutor to explain the meaning of the error or give one smaller example. Keep the solution hidden until you have tested your own attempt.

The reference lives in `solutions/foundations.py`. The command `python3 check.py 3 --reference` verifies the supplied answer. It leaves your work untouched. Passing the reference check tells you that the checker works. Use the ordinary command without that flag to assess your work. Running the work file directly is a week 8 task.

## What to finish each week

### 1. Numbers and names

Write `hours` and `squared_error`. Use `*` for multiplication and `/` for division. Predict the result for zero runs. If a prediction is 3 below its target, then 3 above, which has the larger squared error? Explain why you can multiply a returned number by two.

### 2. Decisions and loops

Write `count_at_least` and `mean`. Make a paper table with one row per item and a column for the total so far. Trace scores 1, 2, 3, 2 with a threshold of 2. Convert the count to a percentage. Explain why an empty list has a count of zero but no defined mean. Write your own test for a list of one negative value.

### 3. Functions and pairs

Write `mse`. Draw two columns for predictions and targets. Draw lines between matching entries. For [1, 4] and [2, 2], the two errors are −1 and 2. Square them separately. The average is 2.5. Test perfect predictions, empty inputs and extra targets. Explain how pairing with `zip` alone can drop an example.

### 4. Test and explain

Write `test_mse`. Its input is a function you can call. Use `assert` to state a property you expect to hold. For an expected error, use `try`, `except ValueError` and `else`. The checker gives your tests a correct implementation and four deliberately flawed variants. Make sure your tests catch all four.

Then temporarily divide by the wrong count in your week 3 code. Run the week 3 check. Record the first failing input, your diagnosis and the repair. Restore the calculation. Rerun both checks. Write the function again from a blank file in 25 minutes. Commit the code, tests and a short failure report to your own local Git repository.

### 5. Functions as equations

Write `linear`, `inverse` and `exponent_table`. Plot y = 2x + 3 at x = −2, 0 and 2. Recover x from each y. Draw a horizontal line for a zero slope and explain why you cannot recover a unique input. Use `import math` for `math.log2`. In Python, `2 ** n` raises two to the nth power.

### 6. Records and files

Write `read_runs`. Inspect `work/runs.csv` in a text editor. Mark each valid row by hand. The file has one header, five valid records and six rejected records. Line 4 is a real zero. Line 5 lacks a loss. The step must be a nonnegative integer. Reject missing names, extra fields and nonfinite numbers. Keep the fixture unchanged so the tests stay reproducible.

Use a separate copy to test one new bad row. Write down its line number before running your parser. Explain what changes if you silently discard genuine zeros.

### 7. Tests and complexity

Write `repeated_counts` and `one_pass_counts`. Before running the test, predict how the runtime might change when the input doubles. The checker reports median times over five trials for 250, 500 and 1,000 tokens. Record the three rows and compare ratios. Explain why small timing differences can come from system noise. Describe how much space the dictionary uses as the number of unique tokens grows. The checker cannot verify your algorithm's complexity by timing alone.

### 8. A reproducible command

Write `summary` and `main`. The guard at the bottom of your file passes arguments to `main` when you run the file directly. It keeps the command from running when another program imports your calculations. Output the table on standard output. Send the rejection count and errors separately to standard error.

Run the following from the kit folder. Create the output folder if needed. Each command with a > saves only the CSV. The comparison prints nothing when their contents match. The final command displays the preceding command's exit code.

```bash
mkdir -p runs
python3 work/foundations.py work/runs.csv > runs/summary-a.csv
python3 work/foundations.py work/runs.csv > runs/summary-b.csv
cmp runs/summary-a.csv runs/summary-b.csv
python3 work/foundations.py work/missing.csv
echo $?
```

Expect six rejected records and this table for the supplied fixture.

```csv
run,mean_loss
alpha,1.250000
beta,2.000000
delta,1.500000
```

The missing file should produce a readable error and exit code 2. Save a second small example under a different name and show that your program handles its contents.

### 9. Vectors and similarity

Write `dot`, `norm`, `cosine` and `rank_vectors` with ordinary lists. First draw a horizontal arrow and a vertical arrow. Compute their dot product. Then compare [1, 0] with [8, 0] and [0, 1]. A vector with zero length has no direction. Test the error case. Show one case where ranking by raw dot product changes the order compared with cosine similarity.

### 10. Matrix multiplication

Write `matmul` with three loops. Work out the product of [[1, 2, 3], [4, 5, 6]] and [[1, 2], [3, 4], [5, 6]] on paper. Show how each entry comes from one row and one column. Test an identity matrix, one row and uneven row lengths. Find dimensions for which A times B works and B times A fails. In week 11, compare your loop result with NumPy using double precision.

## What counts as done?

Run the checker on your own file. Close the assistant and the answer key. Explain your method in ordinary language, create one fresh input, predict the result and confirm it. Keep the first failing example and the final passing result in a short log. Automated checks cover selected inputs. A human review should also confirm that you followed the requested method and understand the code.
