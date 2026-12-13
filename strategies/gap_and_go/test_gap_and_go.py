"""Тесты S15 Gap and Go (свеча 2 минуты для краткости)."""
import pandas as pd

from strategies.gap_and_go.signals import gap_and_go
from tests.minute_bars import make_bars


def two_days(open2, c2_close, breakout_close, t_break="09:33"):
    d1 = make_bars([(100, 100, 100, 100)], "2019-05-15 16:00")                  # close вчера 100
    candle = make_bars([(open2, open2 + 1, open2 - 1, open2), (open2, open2 + 1, open2 - 1, c2_close)],
                       "2019-05-16 09:31")                                     # свеча: ts 9:31, 9:32
    brk = make_bars([(c2_close, breakout_close, c2_close, breakout_close)], f"2019-05-16 {t_break}")
    return pd.concat([d1, candle, brk], ignore_index=True)


def test_gap_up_green_candle_breakout():
    bars = two_days(101.0, 101.5, 102.5)                 # гэп +1%, свеча зелёная, high свечи 102
    out = gap_and_go(bars, min_gap=0.005, candle_minutes=2)
    assert out["signal"].tolist() == [0, 0, 0, 1] and out["stop"].iloc[3] == 100.0


def test_no_signal_cases():
    assert (gap_and_go(two_days(101.0, 100.5, 102.5), candle_minutes=2)["signal"] == 0).all()   # свеча красная
    assert (gap_and_go(two_days(100.2, 100.7, 102.5), candle_minutes=2)["signal"] == 0).all()   # гэп 0.2%
    late = two_days(101.0, 101.5, 102.5, t_break="11:01")
    assert (gap_and_go(late, candle_minutes=2)["signal"] == 0).all()                            # после 11:00


def test_gap_down_short():
    out = gap_and_go(two_days(99.0, 98.5, 97.5), candle_minutes=2)
    assert out["signal"].iloc[3] == -1 and out["stop"].iloc[3] == 100.0      # high свечи 99 + 1
