"""S08A VIX RSI (Коннорс, Альварес). Режим C. Карточка h108a_vix_rsi.md.

Вход: daily + колонки VIX (vix.vix_on_days): vix_open, vix_close.
РИСК: look-ahead. VIX close дня t известен в 16:15 — ПОСЛЕ закрытия RTH ES. Поэтому:
  slot="close"     — в 15:59 используем VIX до вчера (RSI по close t−1) и open VIX сегодня;
  slot="next_open" — решение по всему дню t (включая VIX close), исполнение по open t+1.
"""
from indicators import rsi, sma
from execution_daily import enter_leave, targets_to_slots


def vix_rsi(daily, trend_sma=200, vix_rsi_above=90, es_rsi_below=30, es_exit_above=65, slot="close"):
    """Лонг: [close > SMA(trend_sma), если задан]; RSI(2) VIX > vix_rsi_above; open VIX сегодня > close VIX вчера;
    RSI(2) ES < es_rsi_below. Выход: RSI(2) ES > es_exit_above.
    """
    c = daily["sig_close"]
    vix_close = daily["vix_close"]
    vix_rsi2 = rsi(vix_close, 2)
    if slot == "close":
        vix_rsi2 = vix_rsi2.shift(1)                     # в 15:59 известен только вчерашний RSI VIX
    gap_up = daily["vix_open"] > vix_close.shift(1)      # open VIX известен утром — без сдвига
    es_rsi = rsi(c, 2)
    enter = (vix_rsi2 > vix_rsi_above) & gap_up & (es_rsi < es_rsi_below)
    if trend_sma is not None:
        enter &= c > sma(c, trend_sma)
    leave = es_rsi > es_exit_above
    return targets_to_slots(enter_leave(enter, leave), slot)
