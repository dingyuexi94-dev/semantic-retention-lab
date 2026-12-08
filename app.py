"""Streamlit entry point for Beyond the Summary."""
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from semantic_retention.example import SOURCE, SUMMARIES
from semantic_retention.grouping import content_tags, group_stats
from semantic_retention.similarity import analyze
from semantic_retention.text import BINS, decode_txt, word_count
from semantic_retention.vectorize import EMBEDDING, LEXICAL, ModelUnavailable, load_encoder
from semantic_retention.visualization import bins_chart, content_heatmap, position_chart

st.set_page_config(page_title="Beyond the Summary | Semantic Retention Lab", layout="wide")

st.markdown("""
<style>
.block-container{max-width:1180px;padding-top:2.9rem}
.lab-hero{background:linear-gradient(110deg,#282332 48%,#493a56);border-radius:18px;
padding:34px 40px 36px;color:#F7F5F1;margin-bottom:20px;border:1px solid #655076}
.lab-name{color:#D8C7E6;font-size:.76rem;font-weight:700;letter-spacing:.17em;text-transform:uppercase}
.lab-hero h1{color:#F7F5F1;margin:0;padding:.36rem 0 .45rem;font-size:clamp(2rem,5vw,3.1rem);letter-spacing:-.045em}
.lab-hero p{color:#EFE5F4;margin:0;font-size:1.03rem}
[data-testid="stMetric"]{border:1px solid #D8C8E3;border-radius:12px;padding:13px 16px;background:#EFE8F3}
[data-testid="stMetricValue"]{font-weight:700}
</style>
<div class="lab-hero">
  <div class="lab-name">Semantic Retention Lab</div>
  <h1>Beyond the Summary</h1>
  <p>Compare a summary with its source, then inspect where the texts align.</p>
</div>
""", unsafe_allow_html=True)


@st.cache_resource
def local_encoder():
    return load_encoder()


def load_example():
    st.session_state["version_count"] = 2
    st.session_state["source"] = SOURCE
    for index, text in enumerate(SUMMARIES.values(), start=1):
        st.session_state[f"summary_{index}"] = text
    st.session_state["upload_generation"] += 1
    st.session_state.pop("analysis_result", None)


def text_input(label, key, height=130):
    text = st.text_area(label, key=key, height=height, max_chars=100_000)
    upload = st.file_uploader(f"{label} TXT", type=["txt"],
                              key=f"{key}_upload_{st.session_state['upload_generation']}")
    if upload is None:
        return text, None
    try:
        if upload.size > 400_000:
            raise ValueError("Keep TXT files under 400 KB.")
        decoded = decode_txt(upload.getvalue())
        if len(decoded) > 100_000:
            raise ValueError("Keep each text at or below 100,000 characters.")
        st.caption("Using the uploaded TXT for this field.")
        return decoded, None
    except UnicodeDecodeError:
        message = f"{label}: save the TXT as UTF-8 and upload it again."
    except ValueError as error:
        message = f"{label}: {error}"
    st.error(message)
    return "", message


def metrics(analysis, result):
    labels = ("Source words", "Summary words", "Compression", analysis.method)
    values = (f"{analysis.source_words:,}", f"{result.words:,}",
              f"{result.compression:.1%}", f"{result.similarity:.3f}")
    for column, label, value in zip(st.columns(4), labels, values):
        column.metric(label, value)


def group_table(analysis, grouping):
    frame = pd.DataFrame(group_stats(analysis, grouping))
    frame["Mean cosine"] = frame["Mean cosine"].map(lambda value: f"{value:.3f}" if pd.notna(value) else "—")
    st.dataframe(frame, hide_index=True, use_container_width=True)


def display_results(analysis):
    st.caption(f"Active method · {analysis.method}  |  {len(analysis.segments)} source segments")
    similarity, position, content, comparison = st.tabs(
        ["Similarity Analysis", "Positional Analysis", "Content-type Analysis", "Summary Comparison"]
    )
    with similarity:
        chosen = st.selectbox("Summary to inspect", [item.name for item in analysis.summaries])
        result = next(item for item in analysis.summaries if item.name == chosen)
        metrics(analysis, result)
        if analysis.method == LEXICAL:
            st.caption("Lexical similarity measures weighted term overlap. Other summaries in this run influence IDF weights.")
        else:
            st.caption("Embedding similarity compares model representations. High scores can occur despite changes to numbers or negation.")
    with position:
        st.subheader("Similarity along the source")
        st.plotly_chart(position_chart(analysis), use_container_width=True, key="position_profile")
        st.subheader("Five equal-width position bins")
        st.plotly_chart(bins_chart(analysis), use_container_width=True, key="position_bins")
        group_table(analysis, "position")
        st.subheader("Inspect a source segment")
        segment_id = st.selectbox("Source segment", list(range(1, len(analysis.segments) + 1)),
                                  format_func=lambda number: f"Segment {number}")
        segment = analysis.segments[segment_id - 1]
        st.caption(f"Position {segment.position:.1%} · {BINS[segment.bin_index]} · {segment.words} words")
        selected = st.selectbox("Compare segment against", [item.name for item in analysis.summaries])
        paired = next(item for item in analysis.summaries if item.name == selected)
        left, right = st.columns(2)
        left.markdown("**Source segment**")
        left.text(segment.text)
        right.markdown("**Summary**")
        right.text(paired.text)
        right.metric("Segment cosine", f"{paired.segment_scores[segment_id - 1]:.3f}")
        with st.expander("All source segments and scores"):
            st.dataframe(pd.DataFrame([
                {"Segment": item.number, "Position": f"{item.position:.1%}", "Bin": BINS[item.bin_index],
                 "Source text": item.text, "Tags": ", ".join(content_tags(item.text)),
                 **{s.name: round(s.segment_scores[index], 3) for s in analysis.summaries}}
                for index, item in enumerate(analysis.segments)
            ]), hide_index=True, use_container_width=True)
    with content:
        st.subheader("Similarity by content type")
        st.caption("Numeric detects digits. Risk and forward-looking use English cue words. "
                   "Tags may overlap and can miss context or match irrelevant text. An empty cell means there are no tagged segments.")
        st.plotly_chart(content_heatmap(analysis), use_container_width=True, key="content_heatmap")
        group_table(analysis, "content")
    with comparison:
        st.subheader("Compare summary versions")
        if len(analysis.summaries) == 1:
            st.info("Add at least two summary versions to compare their metrics and position profiles.")
        else:
            st.dataframe(pd.DataFrame([
                {"Version": item.name, "Words": item.words, "Compression": f"{item.compression:.1%}",
                 analysis.method: round(item.similarity, 3)} for item in analysis.summaries
            ]), hide_index=True, use_container_width=True)
            st.plotly_chart(position_chart(analysis), use_container_width=True, key="comparison_profile")
            group_table(analysis, "position")
        st.caption("Similarity and compression describe the supplied texts. Check factual claims against the source directly.")


st.session_state.setdefault("upload_generation", 0)
st.session_state.setdefault("version_count", 1)
st.subheader("Text Processing")
st.caption("Paste text or import UTF-8 TXT. An upload takes priority over pasted text in the same field.")
controls = st.columns([2, 2, 1], vertical_alignment="bottom")
with controls[0]:
    method = st.selectbox("Similarity method", [LEXICAL, EMBEDDING],
                          help="TF-IDF measures lexical overlap. Sentence Transformer uses a separately installed, locally cached encoder.")
with controls[1]:
    version_count = st.number_input("Summary versions", min_value=1, max_value=8, key="version_count")
with controls[2]:
    st.button("Load example", on_click=load_example, use_container_width=True,
              help="Loads a short fictional teaching example. Select Analyze to compute scores.")

left, right = st.columns(2)
with left:
    source, source_error = text_input("Source text", "source", height=155)
summaries, errors = {}, [source_error]
with right:
    for number in range(1, version_count + 1):
        name = "Summary text" if version_count == 1 else f"Version {number}"
        text, error = text_input(name, f"summary_{number}", height=155 if version_count == 1 else 100)
        summaries[f"Version {number}"] = text
        errors.append(error)

snapshot = (method, source, tuple(summaries.items()))
previous = st.session_state.get("analysis_result")
if previous and (previous[0] != snapshot or any(errors)):
    st.session_state.pop("analysis_result")

if st.button("Analyze", type="primary", disabled=any(errors)):
    st.session_state.pop("analysis_result", None)
    try:
        if not word_count(source) or not all(word_count(text) for text in summaries.values()):
            raise ValueError("Enter source text and a summary for every selected version.")
        with st.spinner("Computing similarity…"):
            encoder = local_encoder() if method == EMBEDDING else None
            result = analyze(source, summaries, method, encoder)
        st.session_state["analysis_result"] = (snapshot, result)
    except (ValueError, ModelUnavailable) as error:
        st.error(str(error))

if "analysis_result" in st.session_state:
    st.divider()
    display_results(st.session_state["analysis_result"][1])
else:
    st.info("Ready for your text. Add a source and at least one summary, choose a method, then select Analyze.")
