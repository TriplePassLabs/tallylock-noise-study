# How answers are graded

A program grades every answer. No model judges anything. The same rules apply to every model. The code is
`grading.py`, and `tests/test_grading.py` holds the answer shapes it was tested on.

The prompt asks for one last line: "The answer is" followed by the final number for GSM8K, or by the letter of the correct
option for MMLU-Pro. Small models do not always follow that, so the rules accept the other common ways to state an answer.

## Before looking

A finished thinking block (everything up to `</think>`) is dropped. Bold marks, code marks, LaTeX text commands and
LaTeX brackets are removed. `\frac{a}{b}` becomes `a/b`.

## Where the answer is stated

A marker is one of:

- "answer", "correct option", "correct choice", "best option" or "best choice", followed by "is", ":" or "=";
- `####`;
- `\boxed{...}`.

The answer is looked for after the marker, on the same line, or on the next line that has text. In `\boxed{...}` it is
looked for inside the braces. The last marker in the text is tried first. If nothing readable follows it, the marker
before it is tried, and so on.

## Rule N: the final number (GSM8K)

1. After a marker, take the first number. If that line has an equals sign, take the first number after the last one.
2. With no usable marker, take the last number in the text.

Commas, currency signs, percent signs and units are ignored. `18`, `18.00` and `$18` are the same number. The answer
passes when the number equals the dataset's answer exactly.

## Rule L: the final letter (MMLU-Pro)

1. After a marker, take the letter A to J that starts the line, with or without brackets or the word "option". If the
   line starts with something else, take the first letter in round brackets, then the first letter after "option" or
   "choice". A small letter counts only in brackets or at the end of the line, because "a" is also a word.
2. With no usable marker, use the last line: a letter alone, a letter that starts the line as `(C)`, `C.` or `C)`, or
   the only option the line names.

The answer passes when the letter is the dataset's letter. An answer that gives only the text of an option has no
readable letter.

## Answers that do not count

- An answer that hit the length limit counts only if it stated an answer with a marker. The last number of an
  unfinished calculation is not an answer.
- An answer with nothing readable is not passed. It is not an error and it is never guessed.
- A question whose request failed after 4 tries is an error row, which is also not passed. If more than 1% of the
  questions of a run have no answer, the whole run fails, stays in the ledger as a failed run, and is not repeated.

## What the smoke test showed

Before the plan was locked, three smoke tests ran on 80 questions that are not in the study, with two seeds a model. After
the first two, the prompts, the length limits and one rule were changed for these reasons, and no reason was a score.

- The first prompts held an example of the last line: "The answer is 123" for GSM8K and "The answer is (X)" for MMLU-Pro.
  Small models copied it. OLMo 2 wrote a literal "(X)" in 40 of its 80 MMLU-Pro answers, and 15 of them gave no letter at
  all. Phi-4-mini did so in 3 of 80. SmolLM3 sometimes took 123 for the expected answer and looked for its "mistake" until
  the length limit. The prompts now describe the last line in words and hold no example, so there is nothing to copy. In
  the second smoke test no model wrote a literal "(X)".
- The MMLU-Pro prompt of the second smoke test asked for the letter "in parentheses". Granite 4.2 argued with itself about
  what that means: 11 of its 43 cut-off answers quote those words. The prompt now asks for the letter only. The rules read
  it with or without brackets.
- The first length limits were 1,024 tokens for GSM8K and 2,048 for MMLU-Pro. Granite 4.2 reasons at length in the open
  even with thinking off, and 34 of its 160 GSM8K answers and 38 of its 80 MMLU-Pro answers were cut off. Both tests now
  allow 2,800 tokens. That is as much as fits: the context is 4,096 tokens, the most OLMo 2 can take, and the longest
  prompt takes about 1,200.
- A literal "(X)" is still read as no answer, because X is not an option.
- The letter rule first took any small letter at the start of the line for an option, so "The answer is a decrease of 5%"
  was read as A. Small letters now count only in brackets or at the end of the line. All 2,880 answers of the smoke tests
  were graded again with the new rule, and no reading changed.
- In the last smoke test, with the final MMLU-Pro prompt, 1 to 7 of 80 answers of each model that stayed had no readable
  letter. About half of these were cut off. The others gave only a value, or said that no option is right.
