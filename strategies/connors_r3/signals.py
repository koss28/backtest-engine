"""S04 Connors R3. Режим C. Карточка h104_connors_r3.md.

Решения по sig_close (15:59); агрессивный вариант докупает второй контракт (позиция 2).
"""
import numpy as np
import pandas as pd

from indicators import rsi, sma
from execution_daily import targets_to_slots


def connors_r3(daily, trend_sma=200, first_below=60, entry_below=10, exit_above=70, scale_in=False):
    """Лонг: [close > SMA(trend_sma), если задан]; RSI(2) снижался 3 дня подряд, начав ниже first_below; RSI(2) < entry_below.
    Выход: RSI(2) > exit_above. scale_in: если в позиции close < цены первого входа — второй контракт (раз).
    """
    c = daily["sig_close"]
    r = rsi(c, 2)
    # RSI[t−3] < 60, затем RSI[t−2] < RSI[t−3], RSI[t−1] < RSI[t−2], RSI[t] < RSI[t−1]
    falling3 = (r < r.shift(1)) & (r.shift(1) < r.shift(2)) & (r.shift(2) < r.shift(3))
    enter = falling3 & (r.shift(3) < first_below) & (r < entry_below)
    if trend_sma is not None:
        enter &= c > sma(c, trend_sma)
    leave = r > exit_above
    target = pd.Series(np.nan, index=c.index)
    size, entry = 0, np.nan
    for i in range(len(c)):
        if size > 0 and leave.iloc[i]:
            target.iloc[i], size = 0.0, 0
        elif size == 0 and enter.iloc[i]:
            target.iloc[i], size, entry = 1.0, 1, c.iloc[i]
        elif size == 1 and scale_in and c.iloc[i] < entry:
            target.iloc[i], size = 2.0, 2
    return targets_to_slots(target, "close")
