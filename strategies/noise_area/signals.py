"""S09 «Beat the Market»: Noise Area (Zarattini, Aziz, Barbon, 2024). Режим B (execution_positions).

σ_m — средний |close(d, m) / open(d) − 1| в минуту дня m за ПРЕДЫДУЩИЕ lookback дней.
Границы: upper = max(open, close вчера) × (1 + σ_m); lower = min(open, close вчера) × (1 − σ_m).
Проверка только в моменты check_every (10:00, 10:30, … 15:30): лонг выше границы, шорт ниже.
Стоп по VWAP проверяется тоже только в эти моменты: позиция держится, пока close за max(upper, VWAP)
(для шорта — за min(lower, VWAP)). Поэтому правило без состояния: позиция = где close в момент проверки.
"""
import numpy as np
import pandas as pd

from clock import hhmm_to_minute
from resample import daily_rth
from sessions import minute_of_day
from vwap import session_vwap


def noise_sigma(rth, day_open, lookback):
    """σ по минуте дня за прошлые lookback дней для каждого бара RTH (NaN, пока истории мало)."""
    m = minute_of_day(rth["ts"])
    move = (rth["close"] / day_open - 1).abs()
    table = move.groupby([rth["trade_date"], m]).last().unstack()     # строки — дни, колонки — минуты
    # Пропущенная минута = последняя известная цена этого дня (известна к этому моменту)
    table = table.ffill(axis=1)
    # РИСК: look-ahead. Среднее за прошлые дни: rolling по дням, затем shift(1) — сегодняшний день не входит.
    sigma_tbl = table.rolling(lookback).mean().shift(1)
    keys = pd.MultiIndex.from_arrays([rth["trade_date"], m])
    return pd.Series(sigma_tbl.stack().reindex(keys).to_numpy(), index=rth.index)


def noise_area(bars, lookback=14, check_every=30, first_check="10:00", last_check="15:30", vwap_stop=True):
    rth = bars[bars["session"] == "RTH"]
    d = daily_rth(bars)
    day_open = rth["trade_date"].map(d["open"])
    # РИСК: «вчера» = close RTH предыдущего торгового дня; после дня с дырой в данных — неверно.
    prev_close = rth["trade_date"].map(d["close"].shift(1))
    sigma = noise_sigma(rth, day_open, lookback)
    upper = np.maximum(day_open, prev_close) * (1 + sigma)
    lower = np.minimum(day_open, prev_close) * (1 - sigma)
    if vwap_stop:
        vwap, _ = session_vwap(rth)
        upper, lower = np.maximum(upper, vwap), np.minimum(lower, vwap)

    m = minute_of_day(rth["ts"])
    first = hhmm_to_minute(first_check)
    # РИСК: метки баров. «Close в 10:00» = close бара ts 10:00 (минута 9:59–10:00).
    check = (m >= first) & (m <= hhmm_to_minute(last_check)) & ((m - first) % check_every == 0)
    pos = pd.Series(0.0, index=rth.index)
    pos[rth["close"] > upper] = 1.0
    pos[rth["close"] < lower] = -1.0
    pos[sigma.isna() | prev_close.isna()] = 0.0                      # нет истории — не торгуем
    out = pd.DataFrame({"position": np.nan, "stop": np.nan}, index=bars.index)
    out.loc[pos.index[check], "position"] = pos[check]
    return out
