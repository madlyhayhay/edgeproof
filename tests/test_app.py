"""The dashboard, run headless with Streamlit's own test harness."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def app(**query) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    for k, v in query.items():
        at.query_params[k] = v
    return at.run()


def texts(at: AppTest) -> str:
    return "\n".join(str(m.value) for m in list(at.markdown) + list(at.info) + list(at.caption))


def test_landing_page():
    at = app()
    assert not at.exception
    assert "How it works" in texts(at)


def test_example_shows_the_verdict_and_exports():
    at = app(example="fake")
    assert not at.exception
    page = texts(at)
    assert "ep-verdict FAIL" in page and "A fake edge" in page
    labels = {b.proto.label for b in at.get("download_button")}
    assert labels == {"Report (HTML)", "Summary (JSON)", "Gates (CSV)", "Trades (CSV)"}


def test_a_changed_sidebar_marks_the_result_as_stale():
    at = app()
    at.sidebar.button[0].click().run()                    # Run, on the default demo market
    assert not at.exception
    assert "ep-verdict" in texts(at)
    assert "sidebar has changed" not in texts(at)
    spread = next(w for w in at.sidebar.number_input if w.label == "Spread")
    spread.set_value(spread.value * 2).run()
    assert "sidebar has changed" in texts(at)
