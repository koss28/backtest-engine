"""S16 Возврат к VWAP от ±kσ на 5-минутках. Режим B. Карточка h116_vwap_reversion.md.

Лонг: close 5м < VWAP − kσ; затем в течение setup_bars баров RSI(14, 5м) пересекает уровень снизу вверх
-> вход по open следующего бара. Цель — VWAP (выход по close >= VWAP, исполнение open следующего бара).
Стоп — минимум дня на момент сигнала × (1 − stop_pct). Шорт — зеркально.
"""
import numpy as np
import pandas as pd

from clock import hhmm_to_minute
from indicators import rsi
from resample import resample_rth, place_on_minutes
from sessions import minute_of_day
from vwap import session_vwap


def vwap_reversion(bars, k=2.0, rsi_len=14, rsi_level=30, setup_bars=5, start="10:00", end="15:00",
                   stop_pct=0.001, direction="long", minutes=5):
    rth = bars[bars["session"] == "RTH"]
    vwap, sigma = session_vwap(rth)
    five = resample_rth(bars, minutes)
    # VWAP/σ на конец 5м окна = значение на его последней реальной минуте (известно в её ts)
    v = five["last_ts"].map(pd.Series(vwap.to_numpy(), index=rth["ts"].to_numpy()))
    s = five["last_ts"].map(pd.Series(sigma.to_numpy(), index=rth["ts"].to_numpy()))
    c, day = five["close"], five["trade_date"]
    r = rsi(c, rsi_len)                                   # RSI непрерывный через дни (как на графике)
    r_prev = r.groupby(day).shift(1)                      # пересечение — только внутри дня
    m = minute_of_day(five["ts"])
    in_window = (m >= hhmm_to_minute(start)) & (m <= hhmm_to_minute(end))
    sign = 1 if direction == "long" else -1
    if direction == "long":
        stretched = c < v - k * s
        cross = (r_prev < rsi_level) & (r >= rsi_level)
        extreme = five["low"].groupby(day).cummin()
        back_at_vwap = c >= v
    elif direction == "short":
        stretched = c > v + k * s
        cross = (r_prev > 100 - rsi_level) & (r <= 100 - rsi_level)
        extreme = five["high"].groupby(day).cummax()
        back_at_vwap = c <= v
    else:
        raise ValueError(f"неизвестное направление: {direction}")
    # РИСК: look-ahead. Растяжение — на ПРОШЛЫХ барах того же дня (1 … setup_bars назад).
    recent = pd.concat([stretched.groupby(day).shift(i) for i in range(1, setup_bars + 1)], axis=1)
    entry = recent.fillna(False).astype(bool).any(axis=1) & cross & in_window

    five["position"] = np.nan
    five.loc[back_at_vwap, "position"] = 0.0
    five.loc[entry, "position"] = float(sign)
    five["stop"] = np.where(entry, extreme * (1 - sign * stop_pct), np.nan)
    return place_on_minutes(bars, five, ["position", "stop"])
