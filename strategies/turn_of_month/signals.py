"""S06 Turn of the Month. Режим C. Карточка h106_turn_of_month.md."""
from indicators import sma
from execution_daily import enter_leave, targets_to_slots


def turn_of_month(daily, n_before=2, n_after=3, trend_sma=None):
    """Вход на закрытии дня, после которого до конца месяца остаётся n_before торговых дней;
    выход на закрытии n_after-го торгового дня нового месяца. Счёт — по торговым дням, не календарным.
    """
    c = daily["sig_close"]
    month = c.index.to_period("M")
    # РИСК: календарь. Номер дня «с конца месяца» берётся из списка дней в данных — в реальности
    # он известен заранее по календарю биржи (праздники объявлены). Закрыть календарём CME.
    from_end = c.groupby(month).cumcount(ascending=False)       # 0 = последний день месяца
    from_start = c.groupby(month).cumcount() + 1                 # 1 = первый день месяца
    enter = from_end == n_before
    if trend_sma is not None:
        enter &= c > sma(c, trend_sma)
    leave = from_start == n_after
    return targets_to_slots(enter_leave(enter, leave), "close")
