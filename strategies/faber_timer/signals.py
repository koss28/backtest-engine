"""S05 Таймер Фабера (10-месячная SMA). Режим C. Карточка h105_faber_timer.md.

Фьючерс: вне рынка — просто нет позиции (доход «кэша» не нужен: маржа и так лежит на счёте).
"""
from indicators import sma
from execution_daily import enter_leave, targets_to_slots


def faber_timer(daily, rule="monthly", sma_months=10, sma_days=200, rebalance_day=-1, buffer=0.0):
    """monthly: в день ребаланса месяца лонг, если close > SMA закрытий этих дней за sma_months месяцев.
    rebalance_day: −1 = последний торговый день месяца, N >= 1 = N-й торговый день месяца.
    daily: каждый день, close > SMA(sma_days).
    buffer: выход только если close < SMA × (1 − buffer); вход — при close > SMA.
    """
    c = daily["sig_close"]
    if rule == "daily":
        level, check = sma(c, sma_days), c.notna()
    elif rule == "monthly":
        month = c.index.to_period("M")
        if rebalance_day == -1:
            # РИСК: календарь. «Последний торговый день месяца» берём из списка дней в данных —
            # в реальности он известен заранее по календарю биржи. Закрыть календарём CME (sessions, часть Б).
            check = month != month.to_series().shift(-1).to_numpy()
        else:
            check = c.groupby(month).cumcount().to_numpy() + 1 == rebalance_day
        level = sma(c[check], sma_months).reindex(c.index)
    else:
        raise ValueError(f"неизвестное правило: {rule}")
    enter = check & (c > level)
    leave = check & (c < level * (1 - buffer))
    return targets_to_slots(enter_leave(enter, leave), "close")
