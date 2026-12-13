"""S10 ORB по направлению первой свечи (Zarattini & Aziz, 2023). Режим A (execution.run_trades).

Отличие от семейства orb (H001): там сигнал — пробой диапазона по close, здесь — цвет первой свечи,
вход сразу после неё. Варианты 5/15/20/30/60 минут — только параметр minutes (variants.json).
Выход — контракт режима A: signal (+1/−1 на сигнальном баре), stop (цена стопа). Цель — exec.target_r.
"""
import numpy as np
import pandas as pd

from sessions import minute_of_day, RTH_START


def orb_candle(bars, minutes=5, min_body=0.0, long_only=False):
    """Свеча = бары RTH с ts 9:31 … 9:30+minutes. close > open -> лонг, close < open -> шорт,
    |close − open| <= min_body (пт) -> нет сделки. Сигнал — на последнем баре свечи (вход по open
    следующего бара, то есть в 9:30+minutes). Стоп: low свечи для лонга, high — для шорта.
    """
    if not bars["ts"].is_monotonic_increasing:
        raise ValueError("бары не по времени: first/last по свече были бы неверными")
    m = minute_of_day(bars["ts"])
    # РИСК: метки баров. ts = конец минуты: свеча 9:30–9:35 = бары с ts в (9:30, 9:35].
    in_candle = (bars["session"] == "RTH") & (m > RTH_START) & (m <= RTH_START + minutes)
    candle = bars[in_candle]
    g = candle.groupby("trade_date")
    body = g["close"].last() - g["open"].first()
    # РИСК: минуты без сделок пропущены. Сигнал ставим на ПОСЛЕДНИЙ реальный бар свечи.
    last_row = pd.Series(candle.index, index=candle.index).groupby(candle["trade_date"]).last()
    side = np.sign(body).where(body.abs() > min_body, 0)
    if long_only:
        side = side.where(side > 0, 0)
    stop = pd.Series(np.where(side > 0, g["low"].min(), g["high"].max()), index=side.index)

    out = pd.DataFrame(index=bars.index)
    out["signal"] = 0
    out["stop"] = np.nan
    rows = last_row[side != 0]
    out.loc[rows.to_numpy(), "signal"] = side[side != 0].astype(int).to_numpy()
    out.loc[rows.to_numpy(), "stop"] = stop[side != 0].to_numpy()
    return out
