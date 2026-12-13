"""S14 Гэп за вчерашний диапазон RTH -> сделка против гэпа до закрытия. Режим A. Карточка h114_gap_reversal.md.

«Покупка на открытии»: условие известно по open 9:30:00, но open узнаём только как первую сделку.
Консервативно: сигнал на первом баре RTH (ts 9:31), вход по open бара ts 9:32 (в 9:31:00).
"""
import numpy as np
import pandas as pd

from indicators import sma
from resample import daily_rth


def gap_reversal(bars, min_gap=0.0, direction="long", trend_sma=None, stop_pct=None):
    """long: open < low вчера × (1 − min_gap) -> лонг. short: open > high вчера × (1 + min_gap) -> шорт.
    trend_sma: только если close вчера > SMA(trend_sma) дневных закрытий. stop_pct: стоп от close сигнального бара.
    """
    d = daily_rth(bars)
    # РИСК: «вчера» = предыдущий торговый день RTH; после дня с дырой в данных уровни неверны.
    prev_low, prev_high = d["low"].shift(1), d["high"].shift(1)
    side = pd.Series(0, index=d.index)
    if direction in ("long", "both"):
        side[d["open"] < prev_low * (1 - min_gap)] = 1
    if direction in ("short", "both"):
        side[d["open"] > prev_high * (1 + min_gap)] = -1
    if trend_sma is not None:
        # РИСК: look-ahead. Фильтр по закрытию ВЧЕРА: shift(1) после сравнения.
        up = (d["close"] > sma(d["close"], trend_sma)).shift(1, fill_value=False)
        side = side.where(up, 0)

    rth = bars[bars["session"] == "RTH"]
    first_row = pd.Series(rth.index, index=rth.index).groupby(rth["trade_date"]).first()
    side = side.reindex(first_row.index).fillna(0)
    take = side != 0
    rows = first_row[take].to_numpy()
    out = pd.DataFrame({"signal": 0, "stop": np.nan}, index=bars.index)
    out.loc[rows, "signal"] = side[take].astype(int).to_numpy()
    if stop_pct is not None:
        out.loc[rows, "stop"] = bars.loc[rows, "close"].to_numpy() * (1 - side[take].to_numpy() * stop_pct)
    return out
