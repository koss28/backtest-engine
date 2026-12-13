"""S03 IBS + RSI (Quantified Strategies). Режим C. Карточка h103_ibs_rsi.md.

IBS считается по high/low/close RTH до 15:59 (sig_high, sig_low, sig_close) — известны в 15:59.
"""
from indicators import ibs, rsi, sma
from execution_daily import enter_leave, targets_to_slots


def ibs_rsi(daily, ibs_below=0.25, rsi_len=21, rsi_below=45, trend_sma=None):
    """Лонг: IBS < ibs_below и (если rsi_len задан) RSI(rsi_len) < rsi_below [и close > SMA(trend)].
    Выход: на закрытии первого дня, когда close > вчерашнего close.
    """
    c = daily["sig_close"]
    enter = ibs(daily["sig_high"], daily["sig_low"], c) < ibs_below
    if rsi_len is not None:
        enter &= rsi(c, rsi_len) < rsi_below
    if trend_sma is not None:
        enter &= c > sma(c, trend_sma)
    # РИСК: «вчерашний close» — тоже sig_close (15:59) вчера, чтобы сравнивать одинаковые цены.
    leave = c > c.shift(1)
    return targets_to_slots(enter_leave(enter, leave), "close")
