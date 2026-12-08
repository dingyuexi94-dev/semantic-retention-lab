"""Independent lexical and embedding vectorizers."""
import os
from pathlib import Path
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .text import WORDS

LEXICAL = "TF-IDF cosine"
EMBEDDING = "Sentence Transformer cosine"
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class ModelUnavailable(RuntimeError):
    """The optional embedding backend could not produce scores."""


def lexical_vectors(documents):
    return TfidfVectorizer(token_pattern=WORDS).fit_transform(documents)


def load_encoder(model_name=None):
    try:
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer

        requested = model_name or os.environ.get("RETENTION_MODEL", DEFAULT_MODEL)
        path = Path(requested).expanduser()
        # Resolve the cache first. Passing a directory also keeps optional processor
        # lookups inside that directory in downstream Transformers code.
        local_path = path.resolve() if path.is_dir() else snapshot_download(requested, local_files_only=True)
        return SentenceTransformer(str(local_path), local_files_only=True, trust_remote_code=False, device="cpu")
    except Exception as error:
        raise ModelUnavailable(
            "Sentence Transformer is unavailable. Install the optional package and cache the "
            "model locally using the README instructions, then retry. No embedding scores were computed."
        ) from error


def token_windows(text, tokenizer, limit):
    """Bisect at whitespace when possible until each window fits the tokenizer."""
    pending = [text]
    while pending:
        part = pending.pop()
        count = len(tokenizer(part, add_special_tokens=True, truncation=False, verbose=False)["input_ids"])
        if count <= limit:
            yield part, max(1, count - tokenizer.num_special_tokens_to_add(pair=False))
            continue
        if len(part) < 2:
            raise ValueError("The encoder window cannot hold a single character.")
        midpoint = len(part) // 2
        spaces = list(re.finditer(r"\s+", part))
        if spaces:
            split = min(spaces, key=lambda match: abs(match.start() - midpoint)).start()
            if 0 < split < len(part) - 1:
                midpoint = split
        pending.extend([part[midpoint:].strip(), part[:midpoint].strip()])


def embedding_vectors(documents, encoder):
    try:
        windows, weights_by_document = [], []
        for document in documents:
            weights = []
            for window, weight in token_windows(document, encoder.tokenizer, encoder.max_seq_length):
                windows.append(window)
                weights.append(weight)
            weights_by_document.append(weights)
        encoded = encoder.encode(windows, normalize_embeddings=True, show_progress_bar=False)
        vectors = []
        start = 0
        for weights in weights_by_document:
            end = start + len(weights)
            vectors.append(np.average(encoded[start:end], axis=0, weights=weights))
            start = end
        return np.asarray(vectors)
    except Exception as error:
        raise ModelUnavailable("The local encoder could not process these texts. No embedding scores were computed.") from error
