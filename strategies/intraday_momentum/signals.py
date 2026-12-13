"""S11 (Gao, Han, Li, Zhou 2018) и S12 (Baltussen и др. 2021): доходность с вчерашнего закрытия
до времени signal_end предсказывает последние 30 минут. Режим A, без стопа, выход в конце RTH.

S11: signal_end="10:00" (первые 30 мин + ночь); S12: signal_end="15:30" (весь день до 15:30).
"""
import numpy as np
import pandas as pd

from sessions import minute_of_day
from resample import daily_rth
from clock import hhmm_to_minute


def close_at(bars, rth, m, hhmm):
    """Close последнего бара RTH с ts <= hhmm по каждому дню (цена, известная в hhmm)."""
    mask = rth & (m <= hhmm_to_minute(hhmm))
    return bars["close"][mask].groupby(bars["trade_date"][mask]).last()


def intraday_momentum(bars, signal_end="10:00", entry="15:30", k=0.0, sigma_days=60,
                      second_from=None, same_sign=False, long_only=False, holidays=()):
    """r1 = close(signal_end) / close(вчера, 16:00) − 1. Сделка по знаку r1 с open бара после entry.

    holidays — праздники США (NYSE закрыта, ES до 13:00) по календарю: «вчера» для дня после
    праздника = последний обычный день NYSE; в сам праздник сигнала нет.

    k > 0: только |r1| > k × σ(r1) за прошлые sigma_days дней.
    second_from="15:00" и same_sign: r12 = close(entry) / close(second_from) − 1, сделка только при
    совпадении знаков r1 и r12 (S11 вариант b).
    """
    m = minute_of_day(bars["ts"])
    rth = bars["session"] == "RTH"
    day = bars["trade_date"]
    # РИСК: «вчерашнее закрытие» — close последнего бара RTH предыдущего торгового дня (ts 16:00).
    # После дня с дырой в данных (2020-02-28, 2020-06-30) оно неверно — такие дни исключать заранее.
    # РИСК: праздничную сессию ES (закрытие 13:00) «вчерашним закрытием» не считаем: убираем праздники
    # ДО shift, тогда для дня после праздника shift(1) даёт закрытие последнего обычного дня NYSE.
    day_close = daily_rth(bars)["close"]
    day_close = day_close[~day_close.index.isin(pd.to_datetime(list(holidays)))]
    prev_close = day_close.shift(1)
    r1 = close_at(bars, rth, m, signal_end) / prev_close - 1
    side = np.sign(r1)
    if k > 0:
        # РИСК: look-ahead. σ — по ПРОШЛЫМ дням: shift(1) после rolling.
        sigma = r1.rolling(sigma_days).std().shift(1)
        side = side.where(r1.abs() > k * sigma, 0)
    if same_sign:
        r12 = close_at(bars, rth, m, entry) / close_at(bars, rth, m, second_from) - 1
        side = side.where(np.sign(r12).reindex(side.index) == side, 0)
    if long_only:
        side = side.where(side > 0, 0)
    side = side.fillna(0)

    # Сигнальный бар дня — последний бар RTH с ts <= entry; вход — open следующего (в entry:00)
    mask = rth & (m <= hhmm_to_minute(entry))
    sig_row = pd.Series(bars.index[mask], index=bars.index[mask]).groupby(day[mask]).last()
    side = side.reindex(sig_row.index).fillna(0)
    out = pd.DataFrame({"signal": 0, "stop": np.nan}, index=bars.index)
    take = side != 0
    out.loc[sig_row[take].to_numpy(), "signal"] = side[take].astype(int).to_numpy()
    return out
