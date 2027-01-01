# Language data and post-training

**Weeks 33–36 and 45–48 · Python 3.10 or newer · Standard library only**

Use the CPU on your DGX Spark. These small examples isolate mistakes before you spend GPU time. They train no large model and read no external data.

## How to work

Run every command from the course root. Start with one week.

```bash
python3 addons/language/check.py 33
nano addons/language/work.py
python3 addons/language/check.py 33
```

An unfinished function produces a TODO and exit code 1. Complete the functions for that week. Each check calls your functions on example inputs. Keep your previous work as you advance. Weeks 34 and 36 can reuse earlier functions.

1. Predict an answer on paper. Write one test of your own. Turn off AI completion.
2. Implement the functions in `work.py`. Use documentation for syntax. Reproduce the first failure with the smallest input you can find.
3. After your attempt, compare with the reference for **just that week**. Use the commands below with the appropriate week number.
4. Save the prediction, observed result, one missed case and a two-sentence explanation in your lab notes. Rebuild the hardest function the next day.

```bash
python3 addons/language/check.py 33 --demo
python3 addons/language/check.py --demo
python3 addons/language/check.py
```

The second command shows all eight reference results. The third checks all eight weeks of your work. A demonstration can pass while your own file still has unfinished functions. The separate `reference.py` file contains worked solutions.

## Week 33 · Bytes and text

**By hand.** Write `A`, `é` and `Aé` on paper. Count characters. Then count bytes using ASCII A = 65 and the UTF-8 encoding of é = [195, 169]. Can you decode the first two bytes of Aé on their own?

**Code.** Implement `encode` and `decode`. Preserve spaces, case, accents and line breaks. Pass the entire byte stream to the decoder. Test an emoji, an empty string and the two ways to represent an accented character used in the checker.

**Explain.** A byte tokenizer needs 256 ordinary IDs. Show why slicing on byte boundaries can leave an incomplete character. Keep the exact bytes of each example for review.

## Week 34 · Pair merges

**By hand.** Count all adjacent AA pairs in AAAAA. Then underline the matches you can replace without overlap, starting at the left edge. The two counts differ. Give each replacement the ID 256.

**Code.** Write `merge` and `learn_merges`. Start with one byte list per document. Recount pairs after each round. For a tie choose the lexicographically smallest pair, comparing first IDs and then second IDs. Never count a pair across a document boundary.

**Extend.** Train 20 merges on your own short training texts. Apply the saved rules in order to held-out text. For decoding, start a table with single-byte entries 0–255. Append the concatenation of each rule's two entries. Join the selected entries and decode the complete byte stream. Check exact round trips. Compare total bytes per token before and after training. Use the same held-out text both times.

## Week 35 · Clean splits

**By hand.** Group 100 documents into ten families of ten variations. Use families 0–7 for training, 8 for validation and 9 for final testing. Count both families and documents per split.

**Code.** Implement `split`. Compare text after trimming ends and replacing each run of whitespace with one space. Keep the original strings in the returned rows. Insert a whitespace variant of a training document into validation. Verify that the script rejects the split. Remove the injected copy and save the family assignments.

**Explain.** What happens if two versions use different punctuation? For your own texts, split before training the merge rules. Do not use validation or test counts to build the vocabulary.

## Week 36 · Predict one token ahead

**By hand.** For [4, 8, 2], write the two input IDs and two target IDs. A bigram model predicts the next ID from only the previous ID. For a vocabulary of size V use

```text
P(b given a) = (number of a → b transitions + 1) / (outgoing transitions from a + V)
loss = sum of −ln(P) over evaluation transitions / number of evaluation transitions
```

With V = 2 and training documents [0, 1, 0, 1] and [1, 1], calculate the probabilities of 0 → 1 and 1 → 1. Score [0, 1, 1] and [0, 1]. Compare with the uniform baseline ln(2). Natural logs measure the loss in nats.

**Code.** Write `shift` and `bigram_nll`. Accumulate counts only from training. A document with one ID contributes zero transitions. Count all evaluation transitions before dividing. Show how concatenating documents creates an extra pair.

**AI review.** After your own tests pass, ask an assistant for three inputs that might expose a split or boundary error. Calculate the expected results yourself before adding the tests.

## Week 45 · Find a verifier failure

**By hand.** Use the task “reverse AB” and score BA, BA!, B and AB. Exact match requires every symbol and the correct length. Partial credit counts correct positions divided by expected length. An extra suffix is invisible to this partial score.

**Code.** Implement `score`. Generate equal numbers of copy and reverse tasks. Group each source string with all of its task variants in one split. For an audit, include palindromes and score them separately. Compare an always-copy baseline with a system that appends an extra symbol to each correct answer.

**Explain.** Select a primary metric before comparing systems. Record a concrete failure case. Keep final test labels out of prompts to any assistant.

## Week 46 · Supervised loss on answers

**By hand.** In [0, 1, 2, 1, 0], the prompt occupies indices 0 and 1, the answer indices 2 and 3, and padding index 4. A row of logits contains one raw score per possible next ID. Row t predicts the token at index t + 1. For `answer_start=2` and `valid_length=4`, circle the two rows to score.

| Row | Target index | Logits | Include? |
|---|---|---|---|
| 0 | 1 | [0, 0, 0] | No |
| 1 | 2 | [0, 0, ln(2)] | Yes |
| 2 | 3 | [0, 0, 0] | Yes |
| 3 | 4 | [0, 0, 0] | No |

**Code.** Implement `response_nll`. Subtract the row maximum from every logit. Take the log of the sum of the exponentials of these shifted scores. Subtract the shifted target score. Average only over included rows. Change the ignored rows to extreme values and predict the effect.

**Transfer to PyTorch.** Use a raw model forward pass. For logits shaped [B, T, V], drop the last time step, then flatten to [B × (T − 1), V]. Drop the first column of token IDs. Set prompt and padding **targets** to −100 in a copy, then flatten to [B × (T − 1)]. Use `torch.nn.CrossEntropyLoss(ignore_index=-100)` on nonempty targets. If the model already shifts labels internally, avoid a second shift. Compare the CPU float64 loss and gradients on the four rows above. The ignored rows must have zero logit gradient. The prompt can still influence the answer through attention.

## Week 47 · One preference update

**By hand.** Direct preference optimization (DPO) compares two possible answers to one prompt. Sum token log probabilities over each answer. Use the same prompt and answer boundaries for both models.

```text
m = log P(chosen) − log P(rejected)
r = corresponding margin from a fixed reference
z = beta × (m − r)
loss = ln(1 + exp(−z))
d(loss)/dm = −beta / (1 + exp(z))
```

Start with both models assigning probabilities 0.6 and 0.4. Set beta to 0.2. Calculate the loss and derivative. Take one gradient step on the scalar margin at learning rate 1. Predict whether the loss should rise or fall.

**Code.** Implement `preference`. Avoid overflow by using `exp(-abs(z))` and `log1p`. Compare your derivative with a centered difference at a second margin. Swap chosen and rejected in both inputs after the step. Explain why the initial loss alone cannot detect reversed labels.

**Transfer to PyTorch.** Freeze a separate copy of the reference model, set it to evaluation mode and run it under `torch.no_grad()`. Sum selected answer log probabilities per sequence. Compute `-torch.nn.functional.logsigmoid(z)` and average across pairs. Compare the toy loss and derivative in float64. Check that the reference has no gradients and its weights remain unchanged after the policy update.

## Week 48 · Reward and exploration

**By hand.** One action gives a reward of 1 with probability 0.3. The other does so with probability 0.7. Suppose the first observation for action 0 is 1 and the first for action 1 is 0. Explain why choosing the largest observed mean could keep choosing the worse action.

**Code.** Implement `bandit`. Choose an action before reading the rewards in its row. Update only its mean using `old_mean + (reward - old_mean) / new_count`. The checker runs 1,000 simulated rounds. Extend this to ten seeds and compare exploration probabilities 0, 0.1 and 0.3. Use the same reward table across choices of exploration rate within a seed. Report total reward and action counts per seed.

**AI review.** Ask for a competing explanation of your results after you have recorded them. You choose the sampling unit and write the conclusion. A small bandit illustrates exploration. It cannot establish how a specific language model will respond to reinforcement learning.

## Compare the two PyTorch calculations

After your own attempt at weeks 46 and 47, run the reference below. It tests individual loss calculations and one preference update. The larger task of adapting a model is your independent assignment. The examples run on CPU or in your Spark container.

```bash
python3 addons/language/torch_check.py --device cpu
python3 addons/language/torch_check.py --device cuda
```

Expect about 0.89588 nats on the two scored rows above. Check that ignored rows have zero logit gradient. On the preference pair, the loss should fall from 0.69315 to about 0.68320. Explain why the policy margin changes but the reference margin stays fixed.

## Further reading

- [Python Unicode HOWTO](https://docs.python.org/3/howto/unicode.html) gives examples of decoding incomplete byte streams.
- [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) explains target shapes and how ignored class indices affect the mean.
- [Rafailov and colleagues, Direct Preference Optimization](https://arxiv.org/pdf/2305.18290) gives the loss in section 4 and implementation details in appendix B.
