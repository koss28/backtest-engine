"""Тесты S08A VIX RSI: в 15:59 известен только вчерашний VIX close."""
import numpy as np

from strategies.vix_rsi.signals import vix_rsi
from tests.minute_bars import make_daily

NAN = np.nan


def data():
    # ES падает (RSI(2) ES: стр.2 = 0), VIX растёт (RSI(2) VIX: стр.2 = 100, стр.3 = 100);
    # open VIX каждый день выше вчерашнего close. Потом ES растёт -> RSI ES > 65 -> выход.
    return make_daily([100, 99, 98, 97, 99, 101],
                      vix_close=[15, 16, 17, 18, 17, 16], vix_open=[15, 15.5, 16.5, 17.5, 17.5, 16.5])


def test_close_slot_uses_yesterdays_vix_rsi():
    # slot close: RSI VIX сдвинут на день -> на стр.2 ещё NaN (вчера RSI не было), вход только на стр.3
    out = vix_rsi(data(), trend_sma=None)["pos_close"]
    assert np.array_equal(out.to_numpy(), [NAN, NAN, NAN, 1, 0, 0], equal_nan=True)


def test_next_open_slot_uses_full_day():
    out = vix_rsi(data(), trend_sma=None, slot="next_open")["pos_open"]
    # решение на стр.2 (RSI VIX дня 2 = 100) -> исполнение open стр.3
    assert np.array_equal(out.to_numpy(), [NAN, NAN, NAN, 1, 1, 0], equal_nan=True)


def test_trend_filter_blocks():
    assert vix_rsi(data(), trend_sma=2)["pos_close"].max() == 0
