"""Find the final answer in a model's text and grade it. The rules are written down in GRADING.md.

The same rules apply to every model. A model that never states a final answer in a readable way gets None, which
counts as not passed.
"""
from __future__ import annotations

from fractions import Fraction
import re

LETTERS = "ABCDEFGHIJ"
_NUMBER = re.compile(r"(?<![\w.,)])[-+]?\s?\$?\s?[-+]?(\d{1,3}(?:,\d{3})+(?![\d])(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)(?:/(\d+))?|"
                     r"(?<=[\w)$])(\d{1,3}(?:,\d{3})+(?!\d)(?:\.\d+)?|\d+(?:\.\d+)?)")
_PHRASE = re.compile(r"(?:\banswer|\bcorrect (?:option|choice)|\bbest (?:option|choice))\b[^\S\n]*(?:is\b|:|=)[^\S\n]*:?", re.I)
_HASHES = re.compile(r"####")
_BOXED = re.compile(r"\\boxed\s*\{")
_LETTER = r"(?:([A-J])(?![A-Za-z0-9'’])|([a-j])(?=[\])]|[\s.\"'}]*\Z))"      # a small letter only on its own: "a" is also a word
_START = re.compile(rf"[\s:\"'\[({{]*(?:(?i:option|choice|letter)\s*)?[\s:\"'\[({{]*{_LETTER}")
_PAREN = re.compile(r"\(([A-J])\)")
_NAMED = re.compile(rf"\b(?i:option|choice)\s*\(?{_LETTER}")
_ALONE = re.compile(r"[\s\"'(\[]*([A-J])[\s\"')\].:]*\Z")
_LEAD = re.compile(r"\s*(?:\(([A-J])\)|([A-J])[.):])\s")


def clean(text: str) -> str:
    """Drop a finished thinking block and the markup around an answer; words, digits and line breaks stay."""
    text = text.rsplit("</think>", 1)[-1]
    text = text.replace("\u2212", "-").replace("\u00a0", " ").replace("\u202f", " ")
    text = re.sub(r"\\(?:text|textbf|mathbf|mathrm|textrm|mathsf)\s*\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"\1/\2", text)
    text = text.replace("{,}", ",").replace("\\$", "$").replace("\\%", "%")
    text = re.sub(r"\\[,!;: ]", " ", text)
    return re.sub(r"\*\*|__|`|\\[()\[\]]", "", text)


def _segments(text: str, *markers):
    """The text each marker points at, last marker first: the rest of its line, or the next line that has text."""
    found = sorted((match.end(), match.re is _BOXED) for marker in markers for match in marker.finditer(text))
    for end, boxed in reversed(found):
        if boxed:
            yield _braced(text, end)
        else:
            yield next((line for line in text[end:].split("\n") if line.strip(" \t$.:")), "")


def _braced(text: str, start: int) -> str:
    depth = 1
    for index in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[index], 0)
        if depth == 0:
            return text[start:index]
    return text[start:]


def _numbers(text: str) -> list:
    out = []
    for match in _NUMBER.finditer(text):
        value = Fraction((match.group(1) or match.group(3)).replace(",", ""))
        if match.group(2) is not None and int(match.group(2)):
            value /= int(match.group(2))
        out.append(-value if match.group(1) and "-" in match.group(0)[:match.start(1) - match.start()] else value)
    return out


def final_number(text: str, truncated: bool = False) -> Fraction | None:
    """Rule N of GRADING.md."""
    text = clean(text)
    for segment in _segments(text, _PHRASE, _HASHES, _BOXED):
        result = _numbers(segment.rsplit("=", 1)[1]) if "=" in segment else []
        found = result or _numbers(segment)
        if found:
            return found[0]
    if truncated:
        return None
    found = _numbers(text)
    return found[-1] if found else None


def final_letter(text: str, truncated: bool = False) -> str | None:
    """Rule L of GRADING.md."""
    text = clean(text)
    for segment in _segments(text, _PHRASE, _HASHES, _BOXED):
        match = _START.match(segment) or _PAREN.search(segment) or _NAMED.search(segment)
        if match:
            return next(group for group in match.groups() if group).upper()
    if truncated:
        return None
    last = next((line for line in reversed(text.split("\n")) if line.strip()), "")
    match = _ALONE.match(last) or _LEAD.match(last)
    if match:
        return next(group for group in match.groups() if group)
    inside = set(_PAREN.findall(last)) or {(large or small).upper() for large, small in _NAMED.findall(last)}
    return inside.pop() if len(inside) == 1 else None


def show(value) -> str | None:
    """An extracted answer as short text: a letter, a whole number, a decimal or a fraction."""
    if value is None or isinstance(value, str):
        return value
    if value.denominator == 1:
        return str(value.numerator)
    decimal = f"{float(value):.10g}"
    return decimal if Fraction(decimal) == value else f"{value.numerator}/{value.denominator}"


def grade(kind: str, text: str, answer: str, truncated: bool = False) -> tuple[bool, str | None]:
    """(passed, extracted answer) for one question of kind number or letter."""
    if kind == "number":
        value = final_number(text, truncated)
        return value is not None and value == Fraction(answer), show(value)
    value = final_letter(text, truncated)
    return value == answer, value
