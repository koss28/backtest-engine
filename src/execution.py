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


def simulate_trade(day, sig_pos, side, stop, cfg, target=np.nan):
    """Одна сделка внутри торгового дня.

    day     — бары RTH ОДНОГО торгового дня по времени, индекс 0..n-1;
    sig_pos — номер сигнального бара в day; side — +1 лонг / -1 шорт;
    stop    — цена стопа (NaN = без стопа);
    target  — цена цели (NaN = без цели); либо cfg["target_r"] — цель в R от цены входа.
    Выход по времени — open последнего бара day (заявка за минуту до его ts).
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
    has_stop = not np.isnan(stop)
    if has_stop and side * (open_entry - stop) <= 0:
        return None                    # цена уже за стопом: сделку не открываем (карточка)

    tick = cfg["tick_size"]
    slip = cfg["slippage_ticks"] * tick
    entry = open_entry + side * slip   # лонг покупает дороже, шорт продаёт дешевле
    # Цель в R считается от цены входа: лимитная заявка ставится после исполнения входа
    if cfg.get("target_r") is not None and has_stop:
        target = entry + side * cfg["target_r"] * abs(entry - stop)
    has_target = not np.isnan(target)
    if has_target and side * (open_entry - target) >= 0:
        return None                    # цена уже на цели или за ней: входить незачем

    for pos in range(entry_pos, last + 1):
        bar_open = opens[pos]
        # Гэп: бар ПОСЛЕ входа открылся СТРОГО за стопом -> выход по open, а не по цене стопа
        # (open ровно на стопе — обычный стоп, его ловит проверка ниже)
        if has_stop and pos > entry_pos and side * (bar_open - stop) < 0:
            exit_price, reason = bar_open - side * slip, "stop_gap"
        # Гэп через цель: лимитная заявка исполняется по open (лучше цели), без проскальзывания
        elif has_target and pos > entry_pos and side * (bar_open - target) >= 0:
            exit_price, reason = bar_open, "target_gap"
        # Время: рыночная заявка -> open последнего бара day
        # РИСК: конец RTH в сокращённый день берётся из данных, а не из календаря CME.
        elif pos == last:
            exit_price, reason = bar_open - side * slip, "time"
        # Стоп внутри бара. Бар входа проверяем целиком: вход по его open, весь бар — после входа.
        # Стоп проверяется РАНЬШЕ цели: если в баре задеты оба — считаем, что первым был стоп.
        elif has_stop and ((side == 1 and lows[pos] <= stop) or (side == -1 and highs[pos] >= stop)):
            exit_price, reason = stop - side * slip, "stop"
        # РИСК: касание ≠ исполнение. Лимитная цель исполнена, только если цена прошла её на 1 тик.
        elif has_target and ((side == 1 and highs[pos] >= target + tick)
                             or (side == -1 and lows[pos] <= target - tick)):
            exit_price, reason = target, "target"
        else:
            continue
        break

    risk_pts = abs(entry - stop)       # без стопа -> NaN, и pnl_r тоже NaN
    pnl_pts = side * (exit_price - entry)
    pnl_usd = pnl_pts * cfg["point_value"] - 2 * cfg["commission_per_side"]
    return {
        "side": side,
        "signal_ts": day["ts"].iloc[sig_pos],
        "entry_bar_ts": day["ts"].iloc[entry_pos],   # вход по open этого бара (на минуту раньше ts)
        "entry_price": entry,
        "stop": stop,
        "target": target,
        "risk_pts": risk_pts,
        "exit_bar_ts": day["ts"].iloc[pos],
        "exit_price": exit_price,
        "exit_reason": reason,
        "pnl_pts": pnl_pts,
        "pnl_usd": pnl_usd,
        "pnl_r": pnl_usd / (risk_pts * cfg["point_value"]),
    }


def cut_at(day_bars, hhmm):
    """Бары дня до времени выхода включительно + первый бар ПОСЛЕ него (по его open выходим).

    "15:55" -> последний бар — ts 15:56 (минута 15:55–15:56, open = цена 15:55:00).
    """
    hours, mins = hhmm.split(":")
    exit_minute = int(hours) * 60 + int(mins)
    m = (day_bars["ts"].dt.hour * 60 + day_bars["ts"].dt.minute).to_numpy()
    # РИСК: метки баров. Минуты без сделок пропущены: берём первый РЕАЛЬНЫЙ бар с ts > времени выхода.
    after = np.flatnonzero(m > exit_minute)
    if len(after) == 0:
        return day_bars                # день кончился раньше (сокращённый день) — выход в конце дня
    return day_bars.iloc[:after[0] + 1]


TRADE_COLS = ["trade_date", "side", "signal_ts", "entry_bar_ts", "entry_price", "stop", "target", "risk_pts",
              "exit_bar_ts", "exit_price", "exit_reason", "pnl_pts", "pnl_usd", "pnl_r", "roll_window"]


def run_trades(bars, sig, cfg, excluded_days=()):
    """Все сделки по сигналам стратегии. Пока: не больше 1 сигнала в день, только внутри RTH.

    bars — бары с разметкой (sessions.load_sessions); sig — выход стратегии с ТЕМ ЖЕ индексом
    (signal, stop; необязательно target);
    cfg — издержки + необязательно target_r (цель в R) и exit_at ("15:55": рыночная заявка в 15:55:00,
    то есть open бара ts 15:56; по умолчанию — open последнего бара RTH);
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
        if cfg.get("exit_at") is not None:
            day_bars = cut_at(day_bars, cfg["exit_at"])
        day_sig = sig.loc[day_bars.index]
        found = np.flatnonzero(day_sig["signal"].to_numpy() != 0)
        if len(found) == 0:
            skipped.append({"trade_date": day, "reason": "after_exit_time"})
            continue
        pos = int(found[0])                                   # номер сигнального бара в дне
        side = int(day_sig["signal"].iloc[pos])
        stop = float(day_sig["stop"].iloc[pos])
        target = float(day_sig["target"].iloc[pos]) if "target" in day_sig else np.nan
        t = simulate_trade(day_bars.reset_index(drop=True), pos, side, stop, cfg, target)
        if t is None:
            skipped.append({"trade_date": day, "reason": "no_entry"})
            continue
        t["trade_date"] = day
        t["roll_window"] = bool(day_bars["roll_window"].iloc[0])
        trades.append(t)
    return pd.DataFrame(trades, columns=TRADE_COLS), pd.DataFrame(skipped, columns=["trade_date", "reason"])
