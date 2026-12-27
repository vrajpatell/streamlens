"""Word error rate as a live metric, and a comparator that tolerates small transcript changes."""

from __future__ import annotations

import re
from typing import Any

from streamlens import Difference
from streamlens.plugins import Plugin


def words(value: Any) -> list[str]:
    text = value.get("text", "") if isinstance(value, dict) else value or ""
    return re.findall(r"[\w']+", str(text).lower())


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    """Substitutions, insertions, and deletions between two word sequences."""
    row = list(range(len(hypothesis) + 1))
    for i, expected in enumerate(reference, 1):
        previous, row[0] = row[0], i
        for j, actual in enumerate(hypothesis, 1):
            previous, row[j] = (
                row[j],
                min(row[j] + 1, row[j - 1] + 1, previous + (expected != actual)),
            )
    return row[-1]


class WordErrorRate:
    """Errors divided by reference words, over all labelled items so far."""

    def __init__(self) -> None:
        self.errors = self.total = 0

    def update(self, input: Any, output: Any, label: Any) -> None:
        if label is not None:
            reference = words(label)
            self.errors += edit_distance(reference, words(output))
            self.total += len(reference)

    def value(self) -> float | None:
        return self.errors / self.total if self.total else None


def similar_transcript(baseline: Any, candidate: Any, *, allowed: float = 0.1) -> Difference | None:
    """Report a change only if more than 10% of the words differ. Case and punctuation do not
    count."""
    reference, hypothesis = words(baseline), words(candidate)
    if not reference and not hypothesis:
        return None
    rate = edit_distance(reference, hypothesis) / max(1, len(reference))
    if rate <= allowed:
        return None
    return Difference("transcript", f"{rate:.0%} of the words differ", rate)


plugin = Plugin(
    name="wer",
    version="0.1.0",
    description="Word error rate for speech recognition",
    metrics={"word_error_rate": WordErrorRate},
    comparators={"transcript": similar_transcript},
)
