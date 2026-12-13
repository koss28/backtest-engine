"""Тесты S14: гэп за вчерашний диапазон RTH."""
import numpy as np
import pandas as pd
import pytest

from strategies.gap_reversal.signals import gap_reversal
from tests.minute_bars import make_bars


def two_days(open2):
    # День 1 (RTH): high 105, low 95, close 100. День 2: бар 9:30 (премаркет), 9:31 (open = open2), 9:32.
    d1 = make_bars([(100, 105, 95, 100), (100, 100, 100, 100)], "2019-05-15 15:59")
    d2 = make_bars([(open2, open2, open2, open2)] * 3, "2019-05-16 09:30")
    return pd.concat([d1, d2], ignore_index=True)


def test_gap_down_long_on_first_rth_bar():
    bars = two_days(94.0)
    out = gap_reversal(bars)
    assert out["signal"].tolist() == [0, 0, 0, 1, 0]                     # бар ts 9:31, не премаркет 9:30
    assert np.isnan(out["stop"]).all()
    assert (gap_reversal(two_days(96.0))["signal"] == 0).all()           # внутри вчерашнего диапазона


def test_min_gap_short_and_stop_pct():
    assert (gap_reversal(two_days(94.0), min_gap=0.02)["signal"] == 0).all()   # 94 > 95 × 0.98 = 93.1
    out = gap_reversal(two_days(106.0), direction="short", stop_pct=0.01)
    assert out["signal"].iloc[3] == -1 and out["stop"].iloc[3] == pytest.approx(106 * 1.01)
    assert (gap_reversal(two_days(106.0))["signal"] == 0).all()          # только лонг по умолчанию


def test_trend_filter_uses_yesterday():
    # SMA(1) вчера = close вчера -> close > SMA ложно -> фильтр не пускает
    assert (gap_reversal(two_days(94.0), trend_sma=1)["signal"] == 0).all()
