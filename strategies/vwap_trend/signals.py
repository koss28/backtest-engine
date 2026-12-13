"""S13 VWAP Trend Trading (Zarattini & Aziz, 2023). Режим B: перевороты по стороне от VWAP.

Рабочая версия из PROMPTS; сверка с первоисточником — в карточке h113_vwap_trend.md.
"""
import numpy as np
import pandas as pd

from clock import hhmm_to_minute
from sessions import minute_of_day, RTH_START
from vwap import session_vwap


def vwap_trend(bars, every=1, min_dev=0.0, first_entry="09:35", long_only=False, price="hlc3"):
    """На барах проверки (каждые every минут от 9:30, не раньше first_entry):
    close > VWAP × (1 + min_dev) -> лонг; close < VWAP × (1 − min_dev) -> шорт (или 0 при long_only);
    между полосами — позиция не меняется. Выход в конце дня — движок.
    """
    rth = bars[bars["session"] == "RTH"]
    vwap, _ = session_vwap(rth, price=price)
    m = minute_of_day(rth["ts"])
    check = (m >= hhmm_to_minute(first_entry)) & ((m - RTH_START) % every == 0)
    pos = pd.Series(np.nan, index=rth.index)
    pos[rth["close"] > vwap * (1 + min_dev)] = 1.0
    pos[rth["close"] < vwap * (1 - min_dev)] = 0.0 if long_only else -1.0
    out = pd.DataFrame({"position": np.nan, "stop": np.nan}, index=bars.index)
    out.loc[pos.index[check], "position"] = pos[check]
    return out
