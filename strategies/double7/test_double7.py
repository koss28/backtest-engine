"""Тесты S02 Double 7s (окна 3 дня для краткости)."""
import numpy as np

from strategies.double7.signals import double7
from tests.minute_bars import make_daily

NAN = np.nan


def test_entry_at_window_min_exit_at_window_max():
    # стр.2: 3 = min(5, 4, 3) -> вход; стр.3: 2 — тоже минимум, но мы уже в позиции;
    # стр.4: 3 = max(3, 2, 3) -> выход
    out = double7(make_daily([5, 4, 3, 2, 3, 4, 5]), 3, 3, trend_sma=None)
    assert np.array_equal(out["pos_close"].to_numpy(), [NAN, NAN, 1, NAN, 0, NAN, NAN], equal_nan=True)


def test_stop_pct_and_trend_filter():
    closes = [5, 4, 3, 2.8]                    # вход 3, стоп −5% = 2.85; 2.8 < 2.85 -> выход
    out = double7(make_daily(closes), 3, 3, trend_sma=None, stop_pct=0.05)
    assert out["pos_close"].iloc[3] == 0.0
    assert np.isnan(double7(make_daily(closes), 3, 3, trend_sma=None)["pos_close"].iloc[3])
    assert double7(make_daily(closes), 3, 3, trend_sma=2)["pos_close"].isna().all()   # ниже SMA — входа нет
