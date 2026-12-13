"""S02 Double 7s (Коннорс, Альварес). Режим C. Карточка h102_double7.md.

Вход: daily = resample.daily_rth(bars); решения по sig_close (15:59), исполнение в 15:59:00.
"""
import numpy as np
import pandas as pd

from indicators import sma
from execution_daily import targets_to_slots


def double7(daily, entry_window=7, exit_window=7, trend_sma=200, stop_pct=None):
    """Лонг: [close > SMA(trend_sma), если задан] и close = минимум закрытий за entry_window дней (включая сегодня).
    Выход: close = максимум закрытий за exit_window дней. Вариант: стоп stop_pct (0.05 = −5%)
    по закрытию дня от цены входа (цена входа ≈ sig_close дня входа).
    """
    c = daily["sig_close"]
    # РИСК: look-ahead. rolling без center: окно — сегодня и (n−1) прошлых дней.
    enter = c <= c.rolling(entry_window).min()
    if trend_sma is not None:
        enter &= c > sma(c, trend_sma)
    leave = c >= c.rolling(exit_window).max()
    # Состояние (в позиции / цена входа) нужно для стопа — простой цикл по дням
    target = pd.Series(np.nan, index=c.index)
    in_pos, entry = False, np.nan
    for i in range(len(c)):
        if in_pos and (leave.iloc[i] or (stop_pct is not None and c.iloc[i] < entry * (1 - stop_pct))):
            target.iloc[i], in_pos = 0.0, False
        elif not in_pos and enter.iloc[i]:
            target.iloc[i], in_pos, entry = 1.0, True, c.iloc[i]
    return targets_to_slots(target, "close")
