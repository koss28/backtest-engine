"""Модуль 4: исполнение. Сигнал -> сделки: вход, стоп, выход по времени, издержки.

Ничего не знает о том, КАК получен сигнал: принимает общий контракт стратегий
(signal +1/-1 и stop на сигнальном баре). Правила по умолчанию — CLAUDE.md и карточка гипотезы.
Время: ts = КОНЕЦ минуты (NY). Open бара известен в ts − 1 мин, high/low/close — в ts.
"""
import numpy as np
import pandas as pd

# Издержки ES по умолчанию (карточка гипотезы может задать свои)
ES_COSTS = {
    "commission_per_side": 3.00,   # $ за контракт за одну сторону
    "slippage_ticks": 1,           # тиков против нас на вход и на любой выход
    "tick_size": 0.25,             # пунктов в тике
    "point_value": 50.0,           # $ за пункт (ES; у MES 5.0)
}


def simulate_trade(day, sig_pos, side, stop, cfg):
    """Одна сделка внутри торгового дня.

    day     — бары RTH ОДНОГО торгового дня по времени, индекс 0..n-1;
    sig_pos — номер сигнального бара в day; side — +1 лонг / -1 шорт; stop — цена стопа.
    Выход по времени — open последнего бара дня (заявка за минуту до конца RTH).
    Возвращает словарь сделки или None, если сделку открыть нельзя.
    """
    # Цены — в простые массивы numpy: в цикле это в разы быстрее, чем .iloc у pandas
    opens = day["open"].to_numpy()
    highs = day["high"].to_numpy()
    lows = day["low"].to_numpy()
    last = len(day) - 1
    entry_pos = sig_pos + 1
    # РИСК: look-ahead. Сигнал известен в ts сигнального бара -> вход не раньше open СЛЕДУЮЩЕГО бара.
    if entry_pos >= last:
        return None                    # следующий бар — уже бар выхода (или его нет): входить некогда
    open_entry = opens[entry_pos]
    if side * (open_entry - stop) <= 0:
        return None                    # цена уже за стопом: сделку не открываем (карточка)

    slip = cfg["slippage_ticks"] * cfg["tick_size"]
    entry = open_entry + side * slip   # лонг покупает дороже, шорт продаёт дешевле

    for pos in range(entry_pos, last + 1):
        bar_open = opens[pos]
        # Гэп: бар ПОСЛЕ входа открылся СТРОГО за стопом -> выход по open, а не по цене стопа
        # (open ровно на стопе — обычный стоп, его ловит проверка ниже)
        if pos > entry_pos and side * (bar_open - stop) < 0:
            exit_price, reason = bar_open - side * slip, "stop_gap"
        # Время: заявка за минуту до конца RTH -> open последнего бара дня
        # РИСК: конец RTH в сокращённый день берётся из данных, а не из календаря CME.
        elif pos == last:
            exit_price, reason = bar_open - side * slip, "time"
        # Стоп внутри бара. Бар входа проверяем целиком: вход по его open, весь бар — после входа.
        elif (side == 1 and lows[pos] <= stop) or (side == -1 and highs[pos] >= stop):
            exit_price, reason = stop - side * slip, "stop"
        else:
            continue
        break

    risk_pts = abs(entry - stop)
    pnl_pts = side * (exit_price - entry)
    pnl_usd = pnl_pts * cfg["point_value"] - 2 * cfg["commission_per_side"]
    return {
        "side": side,
        "signal_ts": day["ts"].iloc[sig_pos],
        "entry_bar_ts": day["ts"].iloc[entry_pos],   # вход по open этого бара (на минуту раньше ts)
        "entry_price": entry,
        "stop": stop,
        "risk_pts": risk_pts,
        "exit_bar_ts": day["ts"].iloc[pos],
        "exit_price": exit_price,
        "exit_reason": reason,
        "pnl_pts": pnl_pts,
        "pnl_usd": pnl_usd,
        "pnl_r": pnl_usd / (risk_pts * cfg["point_value"]),
    }


TRADE_COLS = ["trade_date", "side", "signal_ts", "entry_bar_ts", "entry_price", "stop", "risk_pts",
              "exit_bar_ts", "exit_price", "exit_reason", "pnl_pts", "pnl_usd", "pnl_r", "roll_window"]


def run_trades(bars, sig, cfg, excluded_days=()):
    """Все сделки по сигналам стратегии. Пока: не больше 1 сигнала в день, только внутри RTH.

    bars — бары с разметкой (sessions.load_sessions); sig — выход стратегии с ТЕМ ЖЕ индексом;
    excluded_days — дни, исключённые ЗАРАНЕЕ (список из карточки), например дыры в данных.
    Возвращает (trades, skipped): сделки и пропущенные сигналы с причиной.
    """
    # РИСК: inner join / выравнивание. Сигнал обязан относиться ровно к этим барам.
    if not sig.index.equals(bars.index):
        raise ValueError("индекс сигналов не совпадает с индексом баров")
    has_sig = sig["signal"] != 0
    if (has_sig & (bars["session"] != "RTH")).any():
        raise ValueError("сигнал вне RTH: исполнение пока умеет только сделки внутри RTH")
    if has_sig.groupby(bars["trade_date"]).sum().max() > 1:
        raise ValueError("больше одного сигнала в день: пока не поддерживается")
    excluded = set(pd.to_datetime(list(excluded_days)))

    trades, skipped = [], []
    signal_days = set(bars.loc[has_sig, "trade_date"])
    rth = bars[(bars["session"] == "RTH") & bars["trade_date"].isin(signal_days)]
    for day, day_bars in rth.groupby("trade_date"):
        # РИСК: роллы. В день смены контракта не торгуем (правило проекта).
        if day_bars["roll_day"].iloc[0]:
            skipped.append({"trade_date": day, "reason": "roll_day"})
            continue
        if day in excluded:
            skipped.append({"trade_date": day, "reason": "excluded"})
            continue
        day_sig = sig.loc[day_bars.index]
        pos = int(np.flatnonzero(day_sig["signal"].to_numpy() != 0)[0])   # номер сигнального бара в дне
        side = int(day_sig["signal"].iloc[pos])
        stop = float(day_sig["stop"].iloc[pos])
        t = simulate_trade(day_bars.reset_index(drop=True), pos, side, stop, cfg)
        if t is None:
            skipped.append({"trade_date": day, "reason": "no_entry"})
            continue
        t["trade_date"] = day
        t["roll_window"] = bool(day_bars["roll_window"].iloc[0])
        trades.append(t)
    return pd.DataFrame(trades, columns=TRADE_COLS), pd.DataFrame(skipped, columns=["trade_date", "reason"])
