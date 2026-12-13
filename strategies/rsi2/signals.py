"""S01 RSI(2) Коннорса. Режим C (дневной). Карточка h101_rsi2.md, варианты — variants.json.

Вход: daily = resample.daily_rth(bars). «Закрытие дня» для решения = sig_close (close бара ts 15:59):
так решение «на закрытии» честно успевает исполниться в 15:59:00 (exec_close).
Выход — контракт режима C: pos_open / pos_close по дням (execution_daily.run_daily).
"""
from indicators import rsi, sma
from execution_daily import enter_leave, targets_to_slots


def rsi2(daily, rsi_len=2, entry_below=10, exit_rule="rsi", exit_above=80, exit_sma=5,
         trend_sma=None, below_sma=None, slot="close"):
    """A (упрощённый): rsi < entry_below -> лонг; выход rsi > exit_above.
    B (классика): + close > SMA(trend_sma) и close < SMA(below_sma); выход close > SMA(exit_sma).
    """
    # РИСК: look-ahead. Все ряды — по sig_close (известен в 15:59), индикаторы — только по прошлому.
    c = daily["sig_close"]
    r = rsi(c, rsi_len)
    enter = r < entry_below
    if trend_sma is not None:
        enter &= c > sma(c, trend_sma)
    if below_sma is not None:
        enter &= c < sma(c, below_sma)
    if exit_rule == "rsi":
        leave = r > exit_above
    elif exit_rule == "sma":
        leave = c > sma(c, exit_sma)
    else:
        raise ValueError(f"неизвестное правило выхода: {exit_rule}")
    return targets_to_slots(enter_leave(enter, leave), slot)
