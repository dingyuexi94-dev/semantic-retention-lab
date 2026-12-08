"""Score source and segments against each summary in a shared space."""
from dataclasses import dataclass

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .text import Segment, clean_text, source_segments, word_count
from .vectorize import EMBEDDING, LEXICAL, embedding_vectors, lexical_vectors, load_encoder


@dataclass(frozen=True)
class SummaryScore:
    name: str
    text: str
    words: int
    compression: float
    similarity: float
    segment_scores: tuple[float, ...]


@dataclass(frozen=True)
class Analysis:
    segments: list[Segment]
    source_words: int
    method: str
    summaries: list[SummaryScore]


def analyze(source: str, summaries: dict[str, str], method: str = LEXICAL, encoder=None) -> Analysis:
    source = clean_text(source)
    source_words = word_count(source)
    if not source_words:
        raise ValueError("Enter a source document containing words or numbers.")
    cleaned = {name: clean_text(text) for name, text in summaries.items()}
    counts = {name: word_count(text) for name, text in cleaned.items()}
    if not counts or not all(counts.values()):
        raise ValueError("Enter a summary containing words or numbers for every version.")
    segments = source_segments(source)
    documents = [source, *(segment.text for segment in segments), *cleaned.values()]
    if method == LEXICAL:
        vectors = lexical_vectors(documents)
    elif method == EMBEDDING:
        vectors = embedding_vectors(documents, encoder if encoder is not None else load_encoder())
    else:
        raise ValueError("Unknown similarity method.")
    split = 1 + len(segments)
    scores = np.clip(cosine_similarity(vectors[:split], vectors[split:]), -1, 1)
    results = []
    for index, (name, text) in enumerate(cleaned.items()):
        count = counts[name]
        results.append(SummaryScore(name, text, count, 1 - count / source_words,
                                    float(scores[0, index]), tuple(scores[1:, index].tolist())))
    return Analysis(segments, source_words, method, results)
