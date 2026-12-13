"""Тесты S10 ORB по первой свече (minutes = 3 для краткости)."""
import numpy as np
import pytest

from strategies.orb_candle.signals import orb_candle
from tests.minute_bars import make_bars


def day(c3_close=101.0):
    # Свеча 3 мин: бары ts 9:31, 9:32, 9:33 -> open 100, close c3_close, high 102, low 98
    rows = [(90, 150, 50, 95),                       # ts 9:30 — премаркет, в свечу НЕ входит
            (100, 101, 99, 100.5), (100.5, 102, 100, 101.5), (101.5, 101.5, 98, c3_close),
            (101, 101.5, 100.5, 101)]                # ts 9:34 — вход по его open
    return make_bars(rows, "2019-05-16 09:30")


def test_green_candle_long_on_last_candle_bar():
    out = orb_candle(day(101.0), minutes=3)
    assert out["signal"].tolist() == [0, 0, 0, 1, 0]
    assert out["stop"].iloc[3] == 98.0 and out["stop"].isna().sum() == 4


def test_red_candle_short_and_long_only():
    out = orb_candle(day(99.0), minutes=3)
    assert out["signal"].tolist() == [0, 0, 0, -1, 0] and out["stop"].iloc[3] == 102.0
    assert (orb_candle(day(99.0), minutes=3, long_only=True)["signal"] == 0).all()


def test_doji_and_min_body():
    assert (orb_candle(day(100.0), minutes=3)["signal"] == 0).all()               # close = open
    assert (orb_candle(day(100.75), minutes=3, min_body=1.0)["signal"] == 0).all()  # тело 0.75 <= 1


def test_minutes_is_the_only_change_for_variants():
    # 4 минуты: свеча включает бар 9:34 -> close 101, сигнал на баре 9:34
    out = orb_candle(day(99.0), minutes=4)
    assert out["signal"].tolist() == [0, 0, 0, 0, 1] and out["stop"].iloc[4] == 98.0


def test_missing_last_minute_and_order_check():
    bars = day(101.0).drop(index=3).reset_index(drop=True)     # нет бара 9:33
    out = orb_candle(bars, minutes=3)
    assert out["signal"].tolist() == [0, 0, 1, 0]              # сигнал на последнем реальном баре (9:32)
    with pytest.raises(ValueError):
        orb_candle(day().iloc[::-1], minutes=3)
    assert np.isnan(out["stop"].iloc[0])
