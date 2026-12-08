"""Streamlit behavior when the selected model is unavailable."""
from pathlib import Path
import sys

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from semantic_retention import vectorize


def test_streamlit_model_error_never_shows_lexical_results(monkeypatch):
    def unavailable():
        raise vectorize.ModelUnavailable("No embedding scores were computed.")

    monkeypatch.setattr(vectorize, "load_encoder", unavailable)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    app.text_area(key="source").set_value("The club repaired lamps.")
    app.text_area(key="summary_1").set_value("The club fixed lamps.")
    app.button[1].click().run()
    assert len(app.metric) > 0
    app.selectbox[0].select(vectorize.EMBEDDING).run()
    app.button[1].click().run()
    assert not app.exception
    assert app.error[0].value == "No embedding scores were computed."
    assert not app.metric
