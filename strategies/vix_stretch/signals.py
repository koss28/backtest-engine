"""S08B VIX растянут над своей средней (TradingView, VIX/MA10). Режим C. Карточка h108b_vix_stretch.md.

Вход: daily + колонки VIX (vix.vix_on_days): vix_low, vix_close.
РИСК: look-ahead. Low и close VIX дня t известны в 16:15. slot="close" — используем VIX дня t−1 целиком;
slot="next_open" — VIX дня t, исполнение по open t+1.
"""
from indicators import sma
from execution_daily import enter_leave, targets_to_slots


def vix_stretch(daily, ma_len=10, stretch=0.10, slot="next_open"):
    """Лонг: low VIX > SMA(VIX) и close VIX >= (1 + stretch) × SMA(VIX).
    Выход: low VIX < вчерашней SMA(VIX).
    """
    low, close = daily["vix_low"], daily["vix_close"]
    if slot == "close":
        low, close = low.shift(1), close.shift(1)        # в 15:59 известен только вчерашний VIX
    ma = sma(close, ma_len)
    enter = (low > ma) & (close >= (1 + stretch) * ma)
    leave = low < ma.shift(1)
    return targets_to_slots(enter_leave(enter, leave), slot)
