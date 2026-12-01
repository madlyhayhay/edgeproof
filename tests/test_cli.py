import json

import pytest

from edgeproof.cli import _find_strategy, main


def test_demo_then_run(tmp_path, capsys):
    csv = tmp_path / "DEMO.csv"
    main(["demo", "--kind", "random_walk", "--years", "1", "--seed", "2", "--out", str(csv)])
    out = tmp_path / "results"
    main(["run", "--data", str(csv), "--strategy", "donchian", "--tf", "H1",
          "--spread", "0.01", "--contract", "100", "--leverage", "30", "--file-spread",
          "--draws", "5", "--bootstrap", "200", "--out", str(out)])
    printed = capsys.readouterr()
    assert "Parameter check" in printed.out
    assert "no spread column" in printed.err                 # --file-spread on a file without one
    summary = json.loads((out / "summary.json").read_text())
    assert len(summary["probes"]["params"]) == 6
    assert summary["verdict"] in {"PASS", "FRAGILE", "FAIL", "NOT ENOUGH TRADES"}
    assert set(summary["gates"]) == set(summary["gate_values"])
    assert (out / "trades.csv").exists() and (out / "gates.csv").exists()
    pytest.importorskip("plotly")
    page = (out / "report.html").read_text(encoding="utf-8")
    assert summary["verdict"] in page and "Broker settings" in page


def test_preset_is_picked_per_symbol_and_strict_fails_a_fail(tmp_path):
    csv = tmp_path / "XAUUSD_M1.csv"
    main(["demo", "--kind", "random_walk", "--years", "1", "--seed", "3", "--out", str(csv)])
    out = tmp_path / "results"
    with pytest.raises(SystemExit) as stop:
        main(["run", "--data", str(csv), "--strategy", "DonchianBreakout", "--tf", "H1",
              "--draws", "5", "--bootstrap", "200", "--no-probes", "--strict",
              "--out", str(out)])
    assert stop.value.code == 1
    summary = json.loads((out / "summary.json").read_text())    # written before exiting
    assert summary["verdict"] != "PASS"
    gold = summary["markets"]["XAUUSD"]
    assert gold["contract_size"] == 100 and gold["spread"] == pytest.approx(0.20)


def test_bad_parameter_is_a_clean_error(tmp_path):
    csv = tmp_path / "DEMO.csv"                        # never read: the check comes first
    with pytest.raises(SystemExit, match="lookback must be at least 2"):
        main(["run", "--data", str(csv), "--strategy", "donchian", "--param", "lookback=1"])


def test_strategy_lookup():
    assert _find_strategy("donchian", []).__name__ == "DonchianBreakout"
    assert _find_strategy("Z-score extension", []).__name__ == "ZScore"
    with pytest.raises(SystemExit, match="several strategies"):
        _find_strategy("breakout", [])                 # Donchian and inside-bar


def test_user_strategy_folder_is_loaded():
    from pathlib import Path

    from edgeproof.strategies import available
    found, errors = available([Path(__file__).resolve().parents[1] / "my_strategies"])
    assert not errors
    assert any("RSI pullback" in k for k in found)
