"""Тесты S03 IBS + RSI."""
import numpy as np

from strategies.ibs_rsi.signals import ibs_rsi
from tests.minute_bars import make_daily

NAN = np.nan


def test_ibs_entry_exit_on_higher_close():
    # IBS: стр.0 0.5; стр.1 (10.2 − 10) / (12 − 10) = 0.1 -> вход; стр.2: IBS 0.05 — условие входа снова (держим);
    # стр.3: 11 > 10.1 -> выход (IBS 0.5)
    d = make_daily([11, 10.2, 10.1, 11], highs=[12] * 4, lows=[10] * 4)
    out = ibs_rsi(d, ibs_below=0.2, rsi_len=None)
    assert np.array_equal(out["pos_close"].to_numpy(), [NAN, 1, 1, 0], equal_nan=True)


def test_rsi_and_trend_filters_block_entry():
    d = make_daily([11, 10.2, 10.1, 11], highs=[12] * 4, lows=[10] * 4)
    # RSI(2) на стр.1 ещё NaN (одно изменение) -> входа нет; на стр.2 RSI = 0 < 45 -> вход
    out = ibs_rsi(d, ibs_below=0.2, rsi_len=2, rsi_below=45)
    assert np.array_equal(out["pos_close"].to_numpy(), [NAN, NAN, 1, 0], equal_nan=True)
    # фильтр тренда SMA(2): 10.2 < 10.6 и 10.1 < 10.15 -> входов нет
    assert ibs_rsi(d, ibs_below=0.2, rsi_len=None, trend_sma=2)["pos_close"].max() == 0
