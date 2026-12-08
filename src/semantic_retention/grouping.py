"""Overlapping content rules and unweighted group means."""
import re
from statistics import mean

from .text import BINS

CONTENT_RULES = {
    "Numeric": re.compile(r"\d"),
    "Risk": re.compile(r"\b(?:risks?|uncertain(?:ty|ties)?|threats?|hazards?|vulnerab(?:le|ility)|disruption)\b", re.I),
    "Forward-looking": re.compile(r"\b(?:will|expects?|expected|forecasts?|projects?|projected|plans?|aims?|next\s+(?:year|quarter|month|week))\b", re.I),
}


def content_tags(text: str) -> tuple[str, ...]:
    return tuple(label for label, pattern in CONTENT_RULES.items() if pattern.search(text))


def group_stats(analysis, by: str) -> list[dict]:
    if by == "position":
        labels = BINS
        tags = [(BINS[segment.bin_index],) for segment in analysis.segments]
    elif by == "content":
        labels = CONTENT_RULES
        tags = [content_tags(segment.text) for segment in analysis.segments]
    else:
        raise ValueError("Unknown grouping.")
    rows = []
    for summary in analysis.summaries:
        for label in labels:
            values = [score for matched, score in zip(tags, summary.segment_scores) if label in matched]
            rows.append({"Version": summary.name, "Group": label, "Segments": len(values),
                         "Mean cosine": mean(values) if values else None})
    return rows
