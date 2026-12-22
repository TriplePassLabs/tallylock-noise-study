"""The extraction rules on the answer shapes small open models really write."""
from fractions import Fraction

import pytest

import grading

NUMBERS = [
    # the asked form and close relatives
    ("9 * 2 = 18\nThe answer is 18", "18"),
    ("The answer is 18.", "18"),
    ("The answer is: 18", "18"),
    ("The answer is **18**", "18"),
    ("**The answer is 18**", "18"),
    ("**Answer:** 18", "18"),
    ("**Final Answer:**\n18", "18"),
    ("### Final Answer:\n\n**$18**", "18"),
    ("Final answer: $18.00", "18"),
    ("Answer = 18", "18"),
    ("#### 18", "18"),
    ("so 18\n#### $1,234", "1234"),
    # LaTeX
    ("The final answer is $\\boxed{18}$.", "18"),
    ("$$\\boxed{18}$$", "18"),
    ("\\[\n\\boxed{\\$18}\n\\]", "18"),
    ("\\boxed{18 \\text{ dollars}}", "18"),
    ("\\boxed{\\text{18}}", "18"),
    ("\\boxed{1{,}234}", "1234"),
    ("The answer is \\(18\\)", "18"),
    ("The answer is $18$", "18"),
    ("The answer is \\boxed{\\frac{36}{2}}", "18"),
    # money, commas, signs, decimals, units
    ("The answer is $1,234,567", "1234567"),
    ("The answer is 1,000", "1000"),
    ("The answer is -5", "-5"),
    ("The answer is \u22125", "-5"),
    ("The answer is -$5", "-5"),
    ("The answer is 12.50", "12.5"),
    ("The answer is 70%", "70"),
    ("The answer is 18 dollars per day.", "18"),
    ("The answer is Janet makes $18 every day.", "18"),
    ("The answer is 1/2", "0.5"),
    ("The answer is 5 * 8 = 40", "40"),
    ("The answer is x = 40 apples", "40"),
    ("The answer is 40 = forty", "40"),
    # the last statement counts, not the first
    ("The answer is 12. Wait, I forgot one.\nThe answer is 18", "18"),
    ("The first answer is 3.\nSo 3 * 6 = 18.\n\\boxed{18}\nThe answer is 18", "18"),
    # a marker with no number falls back to the marker before it
    ("The answer is 18\n\nI hope this answer is clear.", "18"),
    # no marker: the last number of a finished answer
    ("She has 3 apples and buys 15, so she has 18 apples.", "18"),
    ("5 - 3 = 2", "2"),
    ("It takes 10-20 minutes, or 15 on average.", "15"),
    ("Total: 6 x 3 = 18 eggs", "18"),
    ("2x+3x = 18", "18"),
    # thinking blocks
    ("<think>\nmaybe the answer is 7\n</think>\nThe answer is 18", "18"),
    # shapes from the smoke test
    ("The final number is 342.", "342"),
    ("9 vans carry 72 people.\nThe answer is followed by the final number: 342", "342"),
    ("So 23 meters.\nThe answer is 10'.\n</think>\nThe car travels 23 - 13 = 10 meters.\n\nThe answer is 10", "10"),
    ("The answer is 9861. But if we consider the exact calculation, the answer is 9861.", "9861"),
    ("**The answer is: 5**", "5"),
    ("I cannot solve this.", None),
    ("", None),
]

LETTERS = [
    ("The answer is (C)", "C"),
    ("The answer is (C).", "C"),
    ("the answer is (C) 42 m/s", "C"),
    ("The answer is C", "C"),
    ("The answer is C.", "C"),
    ("The answer is: C", "C"),
    ("**The answer is (C)**", "C"),
    ("The answer is **C**", "C"),
    ("The answer is **(C)**.", "C"),
    ("**Answer:** C", "C"),
    ("**Final Answer:**\n\n(C)", "C"),
    ("### Final Answer:\n**C. 42 m/s**", "C"),
    ("Answer: C) 42 m/s", "C"),
    ("The correct answer is option C.", "C"),
    ("The correct option is (C).", "C"),
    ("The correct answer is Option (C): 42", "C"),
    ("The correct choice is C", "C"),
    ("The best option is C.", "C"),
    ("$\\boxed{C}$", "C"),
    ("\\boxed{\\text{C}}", "C"),
    ("\\boxed{(C)}", "C"),
    ("\\boxed{\\textbf{(C)}~42}", "C"),
    ("The answer is $\\boxed{C}$.", "C"),
    ("The answer is \"C\"", "C"),
    ("The answer is the third one, (C).", "C"),
    ("The answer is 42 m/s, which is option C.", "C"),
    # the last statement counts
    ("The answer is (A). No, that ignores friction.\nThe answer is (C)", "C"),
    ("The answer is (C)\n\nLet me know if the answer is clear.", "C"),
    # words that start with a letter are not letters
    ("The answer is Correct in both cases.", None),
    ("The answer is Boron", None),
    ("The answer is 42 m/s", None),
    ("The answer is a decrease of $100,000.", None),
    ("The answer is a decrease of $100,000, option (C).", "C"),
    ("The answer is the option a buyer would like.", None),
    ("The answer is c", "C"),
    ("The answer is c.", "C"),
    ("The answer is (c) 42 m/s", "C"),
    ("The answer is option c.", "C"),
    ("The answer is a", "A"),
    ("The answer is A because friction is small.", "A"),
    ("The answer is D( )", "D"),
    ("The answer is G( )\n\nor better: The answer is (G)", "G"),
    # no marker: a last line that is an option
    ("So friction wins.\n\n(C)", "C"),
    ("So friction wins.\n\nC", "C"),
    ("So friction wins.\nC. 42 m/s", "C"),
    ("Therefore (C) fits best.", "C"),
    ("Therefore, option C fits best.", "C"),
    ("Either (A) or (C) could be right.", None),
    # shapes from the smoke test
    ("None of the options fits.\n\nThe answer is (X)", None),
    ("If I must choose, 54 g.\n\nThe answer is (X).", None),
    ("The answer is (C), where C is 42 m/s.", "C"),
    ("(A) is wrong because of friction.\nSo we cannot tell.", None),
    ("<think>the answer is (A)</think>\nThe answer is (C)", "C"),
    ("", None),
]


@pytest.mark.parametrize("text,expected", NUMBERS)
def test_numbers(text, expected):
    assert grading.show(grading.final_number(text)) == expected


@pytest.mark.parametrize("text,expected", LETTERS)
def test_letters(text, expected):
    assert grading.final_letter(text) == expected


def test_a_cut_off_answer_needs_a_stated_answer():
    assert grading.final_number("First, 3 * 6 = 18. Next,", truncated=True) is None
    assert grading.final_number("The answer is 18. Let me check with 3", truncated=True) == 18
    assert grading.final_letter("Option (C)", truncated=True) is None
    assert grading.final_letter("The answer is (C) because", truncated=True) == "C"


def test_grade_compares_values_not_text():
    assert grading.grade("number", "The answer is $18.00", "18") == (True, "18")
    assert grading.grade("number", "The answer is 18.5", "18") == (False, "18.5")
    assert grading.grade("number", "The answer is 1/3", "3") == (False, "1/3")
    assert grading.grade("letter", "The answer is (C)", "C") == (True, "C")
    assert grading.grade("letter", "no idea", "C") == (False, None)


def test_show():
    assert [grading.show(value) for value in (Fraction(5, 2), Fraction(7), "B", None)] == ["2.5", "7", "B", None]
