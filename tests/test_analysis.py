from pathlib import Path
import os
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from semantic_retention.grouping import content_tags, group_stats
from semantic_retention.similarity import analyze
from semantic_retention.text import clean_text, decode_txt, source_segments, word_count
from semantic_retention.vectorize import EMBEDDING, LEXICAL, ModelUnavailable, load_encoder, token_windows
from semantic_retention.visualization import bins_chart, content_heatmap, position_chart


@pytest.mark.parametrize("source,summaries", [
    ("", {"A": "summary"}),
    (" \n…", {"A": "summary"}),
    ("source", {}),
    ("source", {"A": "summary", "B": "  "}),
])
def test_empty_text(source, summaries):
    with pytest.raises(ValueError):
        analyze(source, summaries)


def test_utf8_import_and_cleaning():
    assert clean_text(decode_txt(b"\xef\xbb\xbf  Cafe\xcc\x81\r\n \r\n ball  ")) == "Café\n\nball"
    with pytest.raises(UnicodeDecodeError):
        decode_txt(b"\xff")


def test_one_segment_and_sentence_fallback():
    [segment] = source_segments("A small lamp.")
    assert (segment.position, segment.bin_index, segment.words) == (0.5, 2, 3)
    assert len(source_segments("A small lamp. A blue chair.")) == 2


def test_word_weighted_position_and_five_equal_bins():
    source = "one\n\ntwo three\n\nfour five six\n\nseven eight nine ten"
    result = analyze(source, {"A": "one two three"})
    assert [part.position for part in result.segments] == pytest.approx([.05, .20, .45, .80])
    rows = group_stats(result, "position")
    assert [row["Segments"] for row in rows] == [1, 1, 1, 0, 1]
    assert rows[3]["Mean cosine"] is None


def test_identical_and_disjoint_lexical_text():
    result = analyze("amber lantern", {"Same": "amber lantern", "Different": "ocean coral"})
    assert result.method == LEXICAL
    assert [summary.similarity for summary in result.summaries] == pytest.approx([1, 0])
    assert result.summaries[0].compression == 0


def test_paraphrase_can_have_zero_lexical_overlap():
    result = analyze("Children repaired lanterns.", {"Paraphrase": "Kids fixed lights."})
    assert result.summaries[0].similarity == 0


@pytest.mark.parametrize("change", [
    "The workshop will accept 20 broken lamps on Saturday.",
    "The workshop will not accept 12 broken lamps on Saturday.",
])
def test_similar_strings_can_change_claims(change):
    result = analyze("The workshop will accept 12 broken lamps on Saturday.", {"Changed": change})
    assert result.summaries[0].similarity > 0.6


def test_multiversion_counts_compression_and_charts():
    result = analyze("blue chair\n\nred lamp", {"A": "blue chair", "B": "red lamp"})
    assert [item.compression for item in result.summaries] == [0.5, 0.5]
    assert [item.segment_scores for item in result.summaries] == [(1, 0), (0, 1)]
    assert len(position_chart(result).data) == len(bins_chart(result).data) == 2
    assert len(group_stats(result, "position")) == 10


def test_longer_summary_has_negative_compression():
    assert analyze("lamp", {"A": "a blue lamp"}).summaries[0].compression == pytest.approx(-2)
    assert word_count("0.5 café-visit") == 2


def test_overlapping_and_missing_content_categories():
    assert content_tags("12 lamps will arrive despite the risk.") == ("Numeric", "Risk", "Forward-looking")
    result = analyze("A lamp shines.", {"A": "Bright lamp."})
    assert all(row["Segments"] == 0 and row["Mean cosine"] is None
               for row in group_stats(result, "content"))
    assert len(content_heatmap(result).layout.annotations) == 3


def test_content_group_averages_multiple_segments():
    result = analyze("12 lamps\n\n5 chairs\n\nRisk of rain", {"A": "lamps"})
    numeric, risk, outlook = group_stats(result, "content")
    assert numeric["Mean cosine"] == pytest.approx(sum(result.summaries[0].segment_scores[:2]) / 2)
    assert risk["Segments"] == 1 and outlook["Mean cosine"] is None


def test_unavailable_encoder_reports_no_fallback(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(ModelUnavailable, match="No embedding scores were computed"):
        analyze("A wooden chair", {"A": "A chair"}, EMBEDDING)


def test_long_inputs_are_split_and_fit():
    class WhitespaceTokenizer:
        def __call__(self, text, **kwargs):
            return {"input_ids": [0, *range(len(text.split())), 0]}

        def num_special_tokens_to_add(self, **kwargs):
            return 2

    text = "one two three four five six seven eight nine ten"
    windows = list(token_windows(text, WhitespaceTokenizer(), 5))
    assert " ".join(chunk for chunk, _ in windows) == text
    assert sum(weight for _, weight in windows) == 10
    assert all(weight <= 3 for _, weight in windows)


@pytest.mark.skipif(os.getenv("RETENTION_TEST_EMBEDDING") != "1", reason="Requires a locally cached model.")
def test_actual_embedding_model():
    encoder = load_encoder()
    source = "Children repaired lanterns at the library."
    summaries = {"Same": source, "Paraphrase": "Kids fixed lights in a lending hall.",
                 "Different": "A reef shark swims through the tropical ocean."}
    result = analyze(source, summaries, EMBEDDING, encoder)
    same, paraphrase, different = [item.similarity for item in result.summaries]
    assert same == pytest.approx(1, abs=1e-6)
    assert paraphrase > different
    long = analyze(" ".join(["Library volunteers repaired lamps."] * 85), {"A": source}, EMBEDDING, encoder)
    assert len(long.summaries[0].segment_scores) == 85
    assert -1 <= long.summaries[0].similarity <= 1
