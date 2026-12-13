"""Тесты S09 Noise Area: lookback = 1 день, бары только 9:31, 10:00, 16:00."""
import numpy as np
import pandas as pd

from strategies.noise_area.signals import noise_area
from tests.minute_bars import make_bars


def two_days(close_1000_day2, first_bar_day2=(100, 100, 100, 100)):
    # День 1: open 100, close в 10:00 = 101 -> σ(10:00) = |101/100 − 1| = 1%; close в 16:00 = 100.
    rows1 = [("09:31", (100, 100, 100, 100)), ("10:00", (101, 101, 101, 101)), ("16:00", (100, 100, 100, 100))]
    p = close_1000_day2
    rows2 = [("09:31", first_bar_day2), ("10:00", (p, p, p, p))]
    parts = [make_bars([r], f"2019-05-15 {t}") for t, r in rows1] + [make_bars([r], f"2019-05-16 {t}") for t, r in rows2]
    return pd.concat(parts, ignore_index=True)


def pos_day2(out):
    return out["position"].iloc[4]                       # бар дня 2 ts 10:00


def test_upper_lower_and_inside():
    # День 2: upper = max(100, 100) × 1.01 = 101; VWAP(10:00) = (100 + p) / 2
    assert pos_day2(noise_area(two_days(102.0), lookback=1)) == 1.0      # 102 > max(101, 101)
    assert pos_day2(noise_area(two_days(98.0), lookback=1)) == -1.0      # 98 < min(99, 99)
    assert pos_day2(noise_area(two_days(100.5), lookback=1)) == 0.0      # внутри
    out = noise_area(two_days(102.0), lookback=1)
    assert out["position"].iloc[1] == 0.0                                # день 1: истории нет — не торгуем
    assert np.isnan(out["position"].iloc[0]) and np.isnan(out["position"].iloc[3])   # 9:31 — не проверка


def test_vwap_stop_blocks_long_below_vwap():
    # high первого бара 110 -> hlc3 = 103.33; VWAP(10:00) = (103.33 + 101.5) / 2 = 102.4 > 101.5 > upper 101
    bars = two_days(101.5, first_bar_day2=(100, 110, 100, 100))
    assert pos_day2(noise_area(bars, lookback=1)) == 0.0
    assert pos_day2(noise_area(bars, lookback=1, vwap_stop=False)) == 1.0
