"""Text normalization and word-weighted source positions."""
from dataclasses import dataclass
import re
import unicodedata

WORDS = r"[^\W_]+(?:['’.-][^\W_]+)*"
BINS = ("0–20%", "20–40%", "40–60%", "60–80%", "80–100%")


@dataclass(frozen=True)
class Segment:
    number: int
    text: str
    words: int
    position: float
    bin_index: int


def decode_txt(data: bytes) -> str:
    return data.decode("utf-8-sig")


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[^\S\n]+", " ", text)
    return "\n".join(line.strip() for line in text.split("\n")).strip()


def word_count(text: str) -> int:
    return len(re.findall(WORDS, text))


def source_segments(text: str) -> list[Segment]:
    cleaned = clean_text(text)
    chunks = re.split(r"\n{2,}", cleaned)
    if len(chunks) == 1:
        chunks = re.split(r"(?<=[.!?。！？])\s+|\n+", cleaned)
    parts = [(" ".join(chunk.split()), word_count(chunk)) for chunk in chunks]
    total = sum(count for _, count in parts)
    segments = []
    preceding = 0
    for part, count in parts:
        if count:
            position = (preceding + count / 2) / total
            segments.append(Segment(len(segments) + 1, part, count, position, min(4, int(position * 5))))
            preceding += count
    return segments
