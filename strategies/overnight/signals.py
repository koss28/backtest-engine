"""S07 Overnight drift: покупка на закрытии RTH, продажа на открытии RTH следующего дня. Режим C.

Карточка h107_overnight.md. Ночь ES = 16:00 -> 9:30 следующего торгового дня (включая паузу и Globex).
У фьючерса нет дивидендов, поэтому экс-дивидендного гэпа нет.
"""
import numpy as np
import pandas as pd

from indicators import sma


def overnight(daily, weekdays=None, pre_holiday_only=False, trend_sma=None):
    """Каждый день: лонг в слоте close, выход в слоте open следующего дня.
    weekdays — список дней недели входа (0 = пн … 4 = пт); pre_holiday_only — только если следующий
    торговый день не следующий будний (праздник впереди); trend_sma — только при close > SMA.
    """
    c = daily["sig_close"]
    take = pd.Series(True, index=c.index)
    if weekdays is not None:
        take &= c.index.day_of_week.isin(weekdays)
    if pre_holiday_only:
        # РИСК: календарь. Следующий торговый день берём из данных; праздники известны заранее по календарю.
        nxt = c.index.to_series().shift(-1)
        take &= (nxt - c.index.to_series()).dt.days.to_numpy() > np.where(c.index.day_of_week == 4, 3, 1)
    if trend_sma is not None:
        take &= c > sma(c, trend_sma)
    out = pd.DataFrame(index=c.index)
    out["pos_close"] = take.astype(float)                      # 1 — вход, 0 — нет позиции на ночь
    out["pos_open"] = 0.0                                      # утром всегда выходим
    return out[["pos_open", "pos_close"]]
