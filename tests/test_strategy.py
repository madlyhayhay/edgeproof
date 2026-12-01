"""Strategy parameters: what comes in from the command line as text must be
converted, and anything outside a parameter's range must be refused."""

import pytest

from edgeproof.strategies.builtin import DonchianBreakout, MovingAverageCross


def test_text_values_are_converted():
    s = DonchianBreakout(lookback="30", long_only="yes", stop_atr="1.5")
    assert s.p.lookback == 30 and s.p.long_only is True and s.p.stop_atr == 1.5
    assert DonchianBreakout(long_only="false").p.long_only is False


@pytest.mark.parametrize("kw, msg", [
    (dict(long_only="flase"), "true or false"),          # used to become False silently
    (dict(lookback=1), "at least 2"),
    (dict(lookback=10_000), "at most 500"),
    (dict(lookback="2.5"), "whole number"),
    (dict(lookback="twenty"), "whole number"),
    (dict(stop_atr="nan"), "finite"),
    (dict(nope=1), "unknown parameter"),
])
def test_bad_values_are_refused(kw, msg):
    with pytest.raises(ValueError, match=msg):
        DonchianBreakout(**kw)


def test_choices_are_enforced():
    assert MovingAverageCross(kind="SMA").p.kind == "SMA"
    with pytest.raises(ValueError, match="one of"):
        MovingAverageCross(kind="WMA")
