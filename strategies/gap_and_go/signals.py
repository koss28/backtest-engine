"""S15 Gap and Go: гэп + первая свеча в сторону гэпа -> пробой свечи до 11:00. Режим A. Карточка h115.

РИСК: в источнике вход стоп-ордером на касание high/low свечи. Здесь — аппроксимация: пробой по close
бара, вход по open следующего (хуже стоп-ордера на быстром рынке). Стоп-ордер входа — этап 3 («реализм»).
"""
import numpy as np
import pandas as pd

from clock import hhmm_to_minute
from resample import daily_rth
from sessions import minute_of_day, RTH_START


def gap_and_go(bars, min_gap=0.005, candle_minutes=5, until="11:00"):
    """|open / close вчера − 1| >= min_gap; свеча первых candle_minutes закрылась в сторону гэпа;
    первый бар после свечи (ts <= until) с close за high свечи (гэп вверх) / low (вниз) -> сигнал.
    Стоп — противоположный край свечи; цель — exec.target_r.
    """
    d = daily_rth(bars)
    gap = d["open"] / d["close"].shift(1) - 1
    m = minute_of_day(bars["ts"])
    rth = bars["session"] == "RTH"
    day = bars["trade_date"]
    candle_end = RTH_START + candle_minutes
    in_candle = rth & (m > RTH_START) & (m <= candle_end)
    g = bars[in_candle].groupby(day[in_candle])
    c_open, c_close = g["open"].first(), g["close"].last()
    c_high, c_low = g["high"].max(), g["low"].min()
    up_day = (gap >= min_gap) & (c_close > c_open)
    down_day = (gap <= -min_gap) & (c_close < c_open)

    # РИСК: look-ahead. Уровни свечи переносим на бары только ПОСЛЕ свечи (m > candle_end).
    can = rth & (m > candle_end) & (m <= hhmm_to_minute(until))
    long_break = can & day.map(up_day).fillna(False).astype(bool) & (bars["close"] > day.map(c_high))
    short_break = can & day.map(down_day).fillna(False).astype(bool) & (bars["close"] < day.map(c_low))
    any_break = long_break | short_break
    first = any_break & (any_break.groupby(day).cumsum() == 1)

    out = pd.DataFrame({"signal": 0, "stop": np.nan}, index=bars.index)
    out.loc[first & long_break, "signal"] = 1
    out.loc[first & short_break, "signal"] = -1
    out.loc[first & long_break, "stop"] = day.map(c_low)[first & long_break]
    out.loc[first & short_break, "stop"] = day.map(c_high)[first & short_break]
    return out
