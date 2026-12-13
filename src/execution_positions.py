"""Режим B: позиция по барам внутри RTH (S09 Noise Area, S13 VWAP trend, S16 возврат к VWAP).

Стратегия отдаёт по минутным барам:
  position — желаемая позиция ПОСЛЕ закрытия бара t: +1 / 0 / −1; NaN = не менять;
  stop     — (необязательно) уровень жёсткого стопа для входа по сигналу этого бара; NaN = без стопа.
Движок: решение бара t исполняется по open бара t+1 ± проскальзывание; перевороты — закрыть + открыть;
в конце дня (или в cfg["exit_at"]) позиция закрывается. После стопа новый вход — только когда
желаемая позиция стратегии изменится (иначе вход повторялся бы на следующем же баре).
"""
import numpy as np
import pandas as pd

from execution import cut_at

POS_COLS = ["trade_date", "side", "entry_bar_ts", "entry_price", "stop", "exit_bar_ts", "exit_price",
            "exit_reason", "pnl_pts", "pnl_usd"]


def simulate_day(day, want, stops, cfg):
    """Сделки одного дня. day — бары RTH дня (индекс 0..n−1); want, stops — numpy-массивы той же длины."""
    # NaN = «не менять»: протягиваем внутри дня; до первого решения — 0. Через ночь не переносим.
    want = pd.Series(want).ffill().fillna(0).to_numpy()
    opens, highs, lows = day["open"].to_numpy(), day["high"].to_numpy(), day["low"].to_numpy()
    slip = cfg["slippage_ticks"] * cfg["tick_size"]
    last = len(day) - 1
    held, cur, stopped_at, trades = 0, None, None, []

    def close(t, price, reason):
        cur.update(exit_bar_ts=day["ts"].iloc[t], exit_price=price, exit_reason=reason,
                   pnl_pts=cur["side"] * (price - cur["entry_price"]))
        trades.append(cur)

    for t in range(1, last + 1):
        # 1) Решение бара t−1 -> исполнение по open бара t. РИСК: look-ahead — не по close бара t−1.
        target = want[t - 1]
        if stopped_at is not None and target == stopped_at:
            target = 0                                   # после стопа ждём новой желаемой позиции
        else:
            stopped_at = None
        if t == last:
            target = 0                                   # выход по времени: open последнего бара
        if target != held:
            if held != 0:
                close(t, opens[t] - held * slip, "time" if t == last else "signal")
            held, cur = 0, None
            stop = stops[t - 1]
            # Вход, только если open ещё не за стопом
            if target != 0 and (np.isnan(stop) or target * (opens[t] - stop) > 0):
                held = target
                cur = {"side": held, "entry_bar_ts": day["ts"].iloc[t], "entry_price": opens[t] + held * slip,
                       "stop": stop}
        elif held != 0 and not np.isnan(cur["stop"]) and held * (opens[t] - cur["stop"]) < 0:
            # Гэп через стоп у позиции, открытой раньше: выход по open
            close(t, opens[t] - held * slip, "stop_gap")
            held, cur, stopped_at = 0, None, want[t - 1]
            continue
        # 2) Стоп внутри бара t (включая бар входа — весь бар после open)
        if held != 0 and not np.isnan(cur["stop"]):
            if (held == 1 and lows[t] <= cur["stop"]) or (held == -1 and highs[t] >= cur["stop"]):
                close(t, cur["stop"] - held * slip, "stop")
                held, cur, stopped_at = 0, None, want[t - 1]
    return trades


def run_positions(bars, sig, cfg, excluded_days=()):
    """Все сделки режима B. Дни roll_day и excluded_days не торгуются. Возвращает (trades, skipped)."""
    if not sig.index.equals(bars.index):
        raise ValueError("индекс сигналов не совпадает с индексом баров")
    excluded = set(pd.to_datetime(list(excluded_days)))
    stop_col = sig["stop"] if "stop" in sig else pd.Series(np.nan, index=sig.index)
    rth = bars[bars["session"] == "RTH"]
    trades, skipped = [], []
    for day, day_bars in rth.groupby("trade_date"):
        # РИСК: роллы. В день смены контракта не торгуем (правило проекта).
        if day_bars["roll_day"].iloc[0] or day in excluded:
            skipped.append({"trade_date": day, "reason": "roll_day" if day_bars["roll_day"].iloc[0] else "excluded"})
            continue
        if cfg.get("exit_at") is not None:
            day_bars = cut_at(day_bars, cfg["exit_at"])
        want = sig.loc[day_bars.index, "position"].to_numpy(dtype=float)
        stops = stop_col.loc[day_bars.index].to_numpy(dtype=float)
        for t in simulate_day(day_bars.reset_index(drop=True), want, stops, cfg):
            t["trade_date"] = day
            trades.append(t)
    out = pd.DataFrame(trades, columns=POS_COLS)
    out["pnl_usd"] = out["pnl_pts"] * cfg["point_value"] - 2 * cfg["commission_per_side"]
    return out, pd.DataFrame(skipped, columns=["trade_date", "reason"])
