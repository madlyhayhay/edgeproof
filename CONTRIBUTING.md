# Contributing

Bug reports, data formats that don't load, and strategies that expose a gap
in the gates are the most useful things you can send.

## Reporting a data file that won't load

Open an issue with the first ~10 lines of the file (replace prices if you
like - the format is what matters), where it came from (broker, platform,
export menu) and the error message. Please don't attach whole data files.

## Development

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dashboard,dev]"     # Windows: .venv\Scripts\pip
.venv/bin/python -m pytest -q
```

Two rules for changes to the engine or the gates:

1. **Every fill rule has a hand-worked test** in `tests/test_engine.py`. If you
   change how a fill, stop, target or limit order behaves, add or update the
   test whose numbers you can check on paper.
2. **Gate changes need calibration numbers.** Run
   `python examples/calibrate_gates.py` before and after, and put both in the
   pull request. A gate that lets more no-edge strategies through needs a very
   good reason.

## Adding a built-in strategy

Built-ins are examples of the interface, not recommendations. A new one should
show something the others don't (a different order type, a different kind of
stop) and must pass `tests/test_validation.py::test_builtin_strategies_do_not_look_ahead`
- add it to that list.
