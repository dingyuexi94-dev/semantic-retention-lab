![Beyond the Summary — Semantic Retention Lab](assets/banner.svg)

# Beyond the Summary

**Semantic Retention Lab** is a local Streamlit workbench for comparing a source document with one or more summaries. When a summary is shorter than its source, where do the two texts still align, and how does that alignment change when measured through term overlap or embeddings?

A single similarity score can hide differences between the beginning and end of a document or among passages containing numbers and forward-looking language. The app makes these patterns inspectable, down to the individual source segment. This standalone tool uses general NLP methods and ships with an original fictional workshop example.

## Application preview

![Streamlit app at startup with empty source and summary inputs](assets/app-empty.png)

![Position analysis in Streamlit comparing two summaries of the fictional repair workshop example](assets/app-position-demo.png)

The first screenshot shows the default empty state. The second shows interactive Plotly output after manually running the original teaching example. The example illustrates the interface and methods.

## NLP workflow

![Import source and summary text, prepare source segments, score text pairs, and inspect or group the results](assets/workflow.svg)

| Module | What you can explore |
| --- | --- |
| **Text Processing** | Paste or import UTF-8 TXT, segment the source, and inspect word counts and compression. |
| **Similarity Analysis** | Select TF-IDF cosine for lexical overlap or a local Sentence Transformer for embedding similarity. |
| **Positional Analysis** | Trace each summary's scores along the source, compare five position intervals, and read each segment beside a summary. |
| **Content-type Analysis** | Inspect an interactive heatmap and group means for overlapping numeric, risk, and forward-looking tags. |
| **Summary Comparison** | Compare up to eight versions on compression, whole-document cosine, and position profiles within a run. |

## Mathematical methods

Cosine compares either TF-IDF vectors or dense model representations:

$$
\operatorname{cos}(u,v)=\frac{u\cdot v}{\lVert u\rVert_2\,\lVert v\rVert_2}.
$$

A segment's relative position is its word-count midpoint divided by the total source word count. The app assigns that midpoint to one of five equal-width intervals and averages segment scores within each nonempty group. Compression is $1-N_{\mathrm{summary}}/N_{\mathrm{source}}$, so a summary longer than its source has negative compression.

The lexical model fits a shared TF-IDF space for the current run. Embedding mode uses a separately installed and locally cached model. If the model is unavailable, the interface reports the problem without computing substitute scores. See [methodology and limitations](docs/methodology.md) for TF-IDF weighting, long-text pooling, grouping rules, and range definitions.

## Run locally

Python 3.13 was used for local verification. From the project directory:

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
~~~

On macOS or Linux, activate the environment with `source .venv/bin/activate`. Use the loopback URL printed by Streamlit. Paste or upload a source and at least one summary, choose a method, and select **Analyze**. Each text supports up to 100,000 characters, and each TXT upload can be up to 400 KB. **Load example** fills the input fields without running analysis.

The core stack is Python, Streamlit, scikit-learn, NumPy, pandas, and Plotly. TF-IDF runs with the base dependencies. To enable the optional dense model, install Sentence Transformers and cache the public model once:

~~~shell
python -m pip install sentence-transformers==5.7.0
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', trust_remote_code=False)"
~~~

That setup downloads weights if they are absent. Analysis itself loads model files locally. `RETENTION_MODEL` can point to another compatible, trusted local encoder. [Sentence Transformers model API](https://www.sbert.net/docs/package_reference/sentence_transformer/model.html)

## Notebook

Install JupyterLab with `python -m pip install jupyterlab`, start `python -m jupyterlab` from the project directory, and run [semantic_similarity_demo.ipynb](notebooks/semantic_similarity_demo.ipynb) in the project environment. It runs the original teaching example through the same reusable functions, plots position and content groups, and illustrates how numerical changes and negation can preserve surface similarity. The optional embedding cell reports an unavailable model when applicable. The repository notebook has no saved outputs.

## Tests

Run the core suite with `python -m pytest -q`. To also run the locally cached model integration test in PowerShell:

~~~powershell
$env:RETENTION_TEST_EMBEDDING = "1"
python -m pytest -q
~~~

Local verification on Python 3.13.5 passed **18 tests with 1 optional test skipped** in the base run and **19 tests** with cached `all-MiniLM-L6-v2` enabled. The suite covers segmentation, UTF-8 input, exact matches, disjoint terms, paraphrases, changed numbers, negation, five position bins, grouped means, multiple summaries, missing content types, and the Streamlit error shown when the embedding model is unavailable. The notebook was executed in a local Jupyter kernel and is distributed without outputs.

## Limitations and data privacy

Similarity scores describe alignment under the selected representation. They cannot establish factual accuracy, information completeness, or causal information loss. Numeric changes, negation, and implicit details merit direct inspection. The content tags are overlapping English cue rules, and missing groups have undefined means.

Run the app on a trusted local machine. Text stays within the browser-to-Streamlit session and local processing stack. Model installation is a separate network action that does not use submitted text. No paid API, private corpus, programming sample, or original research output is included.

## Repository layout

~~~text
app.py                     Streamlit interface
src/semantic_retention/     Text processing, vectors, scores, groups, and plots
notebooks/                 Original example walkthrough
tests/                     Unit tests and optional model integration test
assets/                    Banner, workflow, and actual application screenshots
docs/methodology.md         Definitions, interpretation, and privacy
requirements.txt           Core app and test dependencies
~~~
