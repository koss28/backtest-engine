"""S17 EMA 9/21 + VWAP + ADX, лонг (TradingView, SPY 5м). Режим A. Карточка h117_ema_vwap_adx.md.

Индикаторы — на 5-минутных барах RTH (EMA, ADX, ATR непрерывны через дни, как на графике).
Сигнал ставится на последнюю реальную минуту 5м окна; вход — open следующей минуты.
"""
import numpy as np
import pandas as pd

from clock import hhmm_to_minute
from indicators import ema, adx, atr, sma
from resample import resample_rth, place_on_minutes, daily_rth
from sessions import minute_of_day, RTH_START
from vwap import session_vwap


def ema_vwap_adx(bars, fast=9, slow=21, adx_len=14, adx_min=20, atr_len=14, atr_mult=1.5,
                 start="09:45", end="15:00", minutes=5, trend15=False, daily_sma=None):
    """Первый за день 5м бар в окне [start, end], где EMA(fast) > EMA(slow), close > VWAP, ADX >= adx_min.
    Стоп: close сигнального бара − atr_mult × ATR (цена входа в момент сигнала неизвестна).
    trend15: ещё EMA(fast) > EMA(slow) на последнем ЗАКРЫТОМ 15м баре. daily_sma: close вчера > SMA(n) дневной.
    """
    rth = bars[bars["session"] == "RTH"]
    vwap, _ = session_vwap(rth)
    five = resample_rth(bars, minutes)
    c, day = five["close"], five["trade_date"]
    v = five["last_ts"].map(pd.Series(vwap.to_numpy(), index=rth["ts"].to_numpy()))
    m = minute_of_day(five["ts"])
    cond = (ema(c, fast) > ema(c, slow)) & (c > v) & (adx(five["high"], five["low"], c, adx_len) >= adx_min)
    cond &= (m >= hhmm_to_minute(start)) & (m <= hhmm_to_minute(end))
    if trend15:
        f15 = resample_rth(bars, 15)
        up15 = pd.Series((ema(f15["close"], fast) > ema(f15["close"], slow)).to_numpy(), index=f15["ts"])
        # РИСК: look-ahead. Берём 15м бар, закончившийся НЕ ПОЗЖЕ конца 5м бара: округление вниз до 15 мин.
        end15 = five["ts"] - pd.to_timedelta((m - RTH_START) % 15, unit="min")
        cond &= end15.map(up15).fillna(False).astype(bool)
    if daily_sma is not None:
        d = daily_rth(bars)
        ok = (d["close"] > sma(d["close"], daily_sma)).shift(1, fill_value=False)   # по закрытию ВЧЕРА
        cond &= day.map(ok).fillna(False).astype(bool)
    first = cond & (cond.groupby(day).cumsum() == 1)
    five["signal"] = first.astype(int)
    five["stop"] = np.where(first, c - atr_mult * atr(five["high"], five["low"], c, atr_len), np.nan)
    return place_on_minutes(bars, five, ["signal", "stop"])
