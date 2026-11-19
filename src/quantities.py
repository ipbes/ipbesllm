"""Shares in questions and passages, for ranking by closeness of numbers.

People remember figures approximately: "up to 30%" or "one third" for a
passage that says "37 per cent" or "more than one third". A passage with a
share near the one in the question ranks higher; "up to", "at least" and
"more than" are not treated as bounds, since the figure is a recollection.

    shares("a figure like up to 30% or one third")   -> [30.0, 33.3]
    closeness([30.0, 33.3], "provide 37 per cent of ...")  -> 0.63
"""
from __future__ import annotations

import re

# Words for fractions, as percentages.
_FRACTIONS = {
    "a half": 50.0, "one half": 50.0, "half": 50.0,
    "a third": 100 / 3, "one third": 100 / 3, "one-third": 100 / 3,
    "two thirds": 200 / 3, "two-thirds": 200 / 3,
    "a quarter": 25.0, "one quarter": 25.0, "one-quarter": 25.0,
    "three quarters": 75.0, "three-quarters": 75.0,
    "a fifth": 20.0, "one fifth": 20.0, "one-fifth": 20.0,
    "two fifths": 40.0, "three fifths": 60.0, "four fifths": 80.0,
    "a tenth": 10.0, "one tenth": 10.0, "one-tenth": 10.0,
    "a majority": 50.0, "majority": 50.0,
}
_FRACTION_RE = re.compile(
    r"\b(" + "|".join(sorted((re.escape(k) for k in _FRACTIONS), key=len, reverse=True)) + r")\b",
    re.IGNORECASE)
# 30%, 30 %, 30 per cent, 30 percent, 30-40% (each end counts).
_PERCENT_RE = re.compile(
    r"(\d{1,3}(?:[.,]\d+)?)(?:\s*(?:–|-|to)\s*(\d{1,3}(?:[.,]\d+)?))?\s*(?:%|per\s?cent\b|percent\b)",
    re.IGNORECASE)

# How far a share may be from the question's and still count, relative to
# the question's value (30% matches 20-40%), and at least this many points.
RELATIVE_TOLERANCE = 0.35
MIN_TOLERANCE = 5.0


def shares(text: str) -> list[float]:
    """The shares (percentages) in `text`, from digits or fraction words."""
    found: list[float] = []
    for m in _PERCENT_RE.finditer(text or ""):
        for g in m.groups():
            if g:
                value = float(g.replace(",", "."))
                if 0 < value <= 100:
                    found.append(value)
    for m in _FRACTION_RE.finditer(text or ""):
        found.append(_FRACTIONS[m.group(1).lower()])
    return found


def closeness(question_shares: list[float], text: str) -> float:
    """1 when `text` has a share equal to one in the question, falling to
    0 at the edge of the tolerance; 0 when none is near."""
    if not question_shares:
        return 0.0
    best = 0.0
    for value in shares(text):
        for q in question_shares:
            tolerance = max(q * RELATIVE_TOLERANCE, MIN_TOLERANCE)
            gap = abs(value - q)
            if gap <= tolerance:
                best = max(best, 1.0 - gap / tolerance)
    return best
