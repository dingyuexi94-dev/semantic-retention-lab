# Methodology

## Unit of analysis

Each run contains one source and one to eight summary versions. The application compares each version with the complete source and with every source segment. It does not generate summaries. The source and summary inputs are processed independently of any original research dataset.

Text is normalized to Unicode NFC, line endings are standardized, and redundant horizontal whitespace is collapsed. Blank lines define paragraphs when more than one paragraph is present. A single paragraph falls back to splitting at sentence punctuation followed by whitespace, or at a line break. This heuristic can split abbreviations incorrectly and is not a language-specific sentence tokenizer. Word counts use Unicode word-like tokens, including digits and internal apostrophes, hyphens and decimal points. These counts are approximate for languages that do not generally separate words with spaces. The segment viewer displays normalized source text.

If segment $i$ contains $n_i$ words and earlier segments contain $b_i$ words, its relative position is

$$
p_i = \frac{b_i+n_i/2}{\sum_j n_j}.
$$

A single segment lies at $0.5$. The five equal-width intervals have boundaries $0, .2, .4, .6, .8, 1$. Internal boundaries belong to the bin to their right. The final bin includes 1. A long segment contributes one score to its midpoint bin, so some bins may remain empty. The position plot connects observed scores as a reading aid.

## Vectorization and cosine

**TF-IDF cosine** represents weighted term overlap. The app fits one lowercase unigram vocabulary on the whole source, all source segments, and all summary versions in the run. For term $t$ and document $d$, the unnormalized weight is

$$
w_{t,d}=\operatorname{count}(t,d)\left(1+\log{\frac{1+N}{1+\operatorname{df}(t)}}\right).
$$

Vectors are L2-normalized. Adding or removing summary versions can change IDF weights and existing lexical scores. Compare versions within a run when a shared vocabulary and weighting are needed. Term order has no direct effect on this method.

**Sentence Transformer cosine** compares dense representations from a locally cached encoder, with all-MiniLM-L6-v2 as the default. The tokenizer checks text against the encoder input limit. Longer text is recursively split at whitespace near its midpoint where possible, or at a character boundary for text without a suitable space. The final representation averages normalized window vectors weighted by window token counts. This preserves access to longer inputs while losing context across window boundaries. The app reports model unavailability and computes no embedding score in that case. [Sentence Transformers model API](https://www.sbert.net/docs/package_reference/sentence_transformer/model.html)

For each representation, cosine is

$$
\operatorname{cos}(u,v)=\frac{u\cdot v}{\lVert u\rVert_2\lVert v\rVert_2}.
$$

The TF-IDF range is $[0,1]$ and the dense cosine range is $[-1,1]$. These ranges do not make scores interchangeable or turn cosine into a fraction of facts retained.

## Compression and grouped statistics

Compression is the fractional reduction in the word count: $1-N_{\mathrm{summary}}/N_{\mathrm{source}}$. It is zero for equal-length texts and negative for a longer summary.

Numeric tags detect a digit anywhere in a segment. Risk and forward-looking tags detect English terms and phrases such as “risk,” “uncertainty,” “will,” or “next quarter.” A segment can belong to several tag categories, appear only in the position grouping, or match a cue word with a different meaning. Spelled-out numbers and implicit or non-English cues can be missed. The rules do not establish the truth of a statement, its temporal orientation in context, or its importance.

Grouped scores are arithmetic means of the matching segment scores for each summary. Counts refer to matched source segments, with a segment counted once within each group. Empty groups have a count of zero and an undefined mean. This is displayed as a missing value in tables and heatmaps.

## Interpretation and privacy

High similarity can coexist with changed quantities, negations, reversed relationships, or unsupported claims. Low lexical overlap can occur for paraphrases. Pooled embeddings can obscure localized omissions and represent some languages and domains poorly. The analysis describes alignment under a particular representation. It cannot establish factual accuracy, complete information coverage, or causal information loss.

Run the app on a trusted local machine. Inputs are sent from the browser to the local Streamlit server, held in its session state or upload memory, and processed without a paid API. The app does not write input files, persist results, or send submitted text to a model service. Installing dependencies or deliberately downloading model weights requires a separate network action. A shared or remotely hosted deployment has a different privacy boundary.
