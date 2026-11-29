import json

import pytest

from edgeproof.cli import main


def test_demo_then_run(tmp_path):
    csv = tmp_path / "DEMO.csv"
    main(["demo", "--kind", "random_walk", "--years", "1", "--seed", "2", "--out", str(csv)])
    out = tmp_path / "results"
    main(["run", "--data", str(csv), "--strategy", "donchian", "--tf", "H1",
          "--spread", "0.01", "--contract", "100", "--leverage", "30",
          "--draws", "5", "--bootstrap", "200", "--out", str(out)])
    summary = json.loads((out / "summary.json").read_text())
    assert summary["verdict"] in {"PASS", "FRAGILE", "FAIL", "NOT ENOUGH TRADES"}
    assert (out / "trades.csv").exists() and (out / "gates.csv").exists()
    pytest.importorskip("plotly")
    assert (out / "report.html").exists()


def test_user_strategy_folder_is_loaded():
    from pathlib import Path

    from edgeproof.strategies import available
    found, errors = available([Path(__file__).resolve().parents[1] / "my_strategies"])
    assert not errors
    assert any("RSI pullback" in k for k in found)
