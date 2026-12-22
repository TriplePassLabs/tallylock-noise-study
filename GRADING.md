# How answers are graded

A program grades every answer. No model judges anything. The same rules apply to all six models. The code is
`grading.py`, and `tests/test_grading.py` holds the answer shapes it was tested on.

The prompt asks for one last line: `The answer is 123` for GSM8K, `The answer is (X)` for MMLU-Pro. Small models do
not always follow that, so the rules accept the other common ways to state an answer.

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
   "choice".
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
