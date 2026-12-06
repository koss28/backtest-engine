"""Семейство ORB: сигналы. Чистая функция "бары -> сигнал", без знания об исполнении.
Варианты (N минут и т.д.) — карточки h###_*.md в этой папке; код у всех вариантов один.

Вход любой стратегии: бары с разметкой (sessions.load_sessions), ts = КОНЕЦ минуты, NY.
Выход любой стратегии — общий контракт для execution.py, таблица с индексом баров:
  signal — +1 (лонг) / -1 (шорт) только на сигнальном баре, иначе 0;
  stop   — цена стопа на сигнальном баре, иначе NaN.
Сигнал по бару ts известен в момент ts; исполнять — не раньше следующего бара (execution.py).
"""
import numpy as np
import pandas as pd

from sessions import minute_of_day, RTH_START


def hhmm_to_minute(text):
    """'15:30' -> 930 (минута от полуночи)."""
    hours, mins = text.split(":")
    return int(hours) * 60 + int(mins)


def orb(bars, minutes=15, last_signal="15:30"):
    """ORB: первый за день close за границей диапазона первых `minutes` минут RTH.

    Стоп — противоположная граница диапазона. Карточки: strategies/orb/h###_*.md.
    """
    # РИСК: присваивание после sort. "Первый за день" считается по порядку строк,
    # поэтому порядок обязан быть по времени. Не сортируем молча — останавливаемся.
    if not bars["ts"].is_monotonic_increasing:
        raise ValueError("бары не по времени: 'первый сигнал дня' был бы неверным")
    m = minute_of_day(bars["ts"])
    rth = bars["session"] == "RTH"
    day = bars["trade_date"]
    range_end = RTH_START + minutes                    # 9:45 при minutes=15

    # РИСК: метки баров. ts = конец минуты: диапазон — бары с ts в (9:30, 9:45].
    in_range = rth & (m > RTH_START) & (m <= range_end)
    # РИСК: look-ahead. max/min — ТОЛЬКО по барам диапазона, а не по всему дню.
    range_high = day.map(bars["high"][in_range].groupby(day[in_range]).max())
    range_low = day.map(bars["low"][in_range].groupby(day[in_range]).min())

    # Сигнал — строго ПОСЛЕ конца диапазона (бар 9:45 — последний бар диапазона)
    can_signal = rth & (m > range_end) & (m <= hhmm_to_minute(last_signal))
    # РИСК: пробой по close (известен в ts). Касание high/low внутри бара — не сигнал.
    long_break = can_signal & (bars["close"] > range_high)
    short_break = can_signal & (bars["close"] < range_low)

    # Только первый пробой дня в любую сторону: счётчик пробоев внутри дня == 1
    any_break = long_break | short_break
    first = any_break & (any_break.groupby(day).cumsum() == 1)
    is_long = first & long_break
    is_short = first & short_break

    out = pd.DataFrame(index=bars.index)
    out["signal"] = 0
    out.loc[is_long, "signal"] = 1
    out.loc[is_short, "signal"] = -1
    out["stop"] = np.nan
    out.loc[is_long, "stop"] = range_low[is_long]
    out.loc[is_short, "stop"] = range_high[is_short]
    return out
