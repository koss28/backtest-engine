"""Режим C: многодневные позиции (стратегии S01–S08) на дневных барах из минуток (resample.daily_rth).

В каждом торговом дне две точки исполнения («слоты»), обе — рыночная заявка ± проскальзывание:
  open  — open первого бара RTH (9:30:00);
  close — open последнего бара RTH (заявка в 15:59:00) = колонка exec_close.
Стратегия отдаёт по дням pos_open и pos_close — позицию ПОСЛЕ слота (+1/0/−1; NaN = не менять).
Решение для слота close можно принимать по данным до 15:59 (sig_close), для слота open — по данным до 9:30.
Позиция держится через ночь и паузу 17–18 — этого прямо требуют дневные стратегии (карточки).
"""
import numpy as np
import pandas as pd


SLOT_NAMES = ("open", "close")
TRADE_COLS_DAILY = ["entry_date", "entry_slot", "side", "entry_price", "exit_date", "exit_slot",
                    "exit_price", "rolls", "max_size", "gross_pts", "costs_usd", "pnl_usd"]


def enter_leave(enter, leave, side=1):
    """Правила «вход / выход» по дням -> решения: side в день входа, 0 в день выхода, иначе NaN (держать).

    Если в один день верны оба условия — побеждает вход (выход относится к уже открытой позиции).
    """
    target = pd.Series(np.nan, index=enter.index)
    target[leave.fillna(False).astype(bool)] = 0.0
    target[enter.fillna(False).astype(bool)] = float(side)
    return target


def targets_to_slots(target, slot="close"):
    """Решения стратегии по дням (позиция после решения дня t; NaN = не менять) -> pos_open / pos_close.

    slot="close": решение по данным до 15:59 исполняется в 15:59:00 того же дня;
    slot="next_open": решение по данным всего дня t (например, VIX в 16:15) — по open дня t+1.
    """
    out = pd.DataFrame({"pos_open": np.nan, "pos_close": np.nan}, index=target.index)
    if slot == "close":
        out["pos_close"] = target
    elif slot == "next_open":
        # РИСК: look-ahead. Сдвиг ВПЕРЁД на день: решение дня t попадает в open дня t+1, не наоборот.
        out["pos_open"] = target.shift(1)
    else:
        raise ValueError(f"неизвестный слот: {slot}")
    return out


def roll_jumps(bars):
    """Скачок склейки на каждой смене контракта: open первого бара нового − close последнего бара старого.

    Индекс — trade_date первого бара нового контракта (roll_day).
    """
    inst = bars["instrument_id"]
    changed = ((inst != inst.shift(1)) & inst.shift(1).notna()).to_numpy()
    pos = np.flatnonzero(changed)
    # РИСК: роллы. В скачок попадает и реальное движение за одну минуту склейки (обычно < 1 пт).
    jumps = bars["open"].to_numpy()[pos] - bars["close"].to_numpy()[pos - 1]
    return pd.Series(jumps, index=pd.DatetimeIndex(bars["trade_date"].to_numpy()[pos]))


def run_daily(daily, pos, jumps, cfg):
    """Позиции по слотам -> сделки и дневной PnL. daily и pos — с одним индексом trade_date.

    Перенос позиции через ролл: из движения цены вычитаем скачок склейки, берём издержки перекладки
    (продать старый + купить новый = 2 стороны). В последнем слоте данных позиция закрывается.
    gross_pts — движение цены × число контрактов за сделку без издержек (за вычетом скачков склейки);
    costs_usd — комиссия и проскальзывание всех сторон, включая перекладки.
    Возвращает (trades, pnl_by_day).
    """
    if not pos.index.equals(daily.index):
        raise ValueError("индекс позиций не совпадает с индексом дневных баров")
    n = 2 * len(daily)
    price = np.empty(n)
    price[0::2] = daily["open"].to_numpy()
    price[1::2] = daily["exec_close"].to_numpy()
    target = np.empty(n)
    target[0::2] = pos["pos_open"].to_numpy(dtype=float)
    target[1::2] = pos["pos_close"].to_numpy(dtype=float)
    target[-1] = 0.0                                    # конец данных — позицию закрываем
    held = pd.Series(target).ffill().fillna(0.0).to_numpy()
    dates = np.repeat(daily.index.to_numpy(), 2)
    # Скачок склейки приходится на слот open дня ролла (контракт сменился ночью, в 20:00 NY)
    adj = np.zeros(n)
    adj[0::2] = jumps.reindex(daily.index).fillna(0.0).to_numpy()

    pv = cfg["point_value"]
    # Одна сторона сделки одного контракта в $: комиссия + проскальзывание
    side_cost = cfg["commission_per_side"] + cfg["slippage_ticks"] * cfg["tick_size"] * pv
    pnl_slot = np.zeros(n)
    trades, cur = [], None
    for k in range(n):
        before = held[k - 1] if k > 0 else 0.0
        if before != 0:
            # РИСК: look-ahead. Позиция, взятая в слоте k−1, зарабатывает движение k−1 -> k, не раньше.
            move = price[k] - price[k - 1] - adj[k]
            pnl_slot[k] += before * move * pv
            cur["gross_pts"] += before * move
            if adj[k] != 0:                             # перекладка через ролл: 2 стороны
                pnl_slot[k] -= abs(before) * 2 * side_cost
                cur["costs_usd"] += abs(before) * 2 * side_cost
                cur["rolls"] += 1
        if held[k] == before:
            continue
        if before * held[k] > 0:                        # та же сторона, другой размер: докупка/частичный выход
            cost = abs(held[k] - before) * side_cost
            pnl_slot[k] -= cost
            cur["costs_usd"] += cost
            cur["max_size"] = max(cur["max_size"], abs(held[k]))
            continue
        if before != 0:                                 # закрыть текущую сделку
            pnl_slot[k] -= abs(before) * side_cost
            cur["costs_usd"] += abs(before) * side_cost
            cur.update(exit_date=dates[k], exit_slot=SLOT_NAMES[k % 2], exit_price=price[k])
            trades.append(cur)
        if held[k] != 0:                                # открыть новую
            pnl_slot[k] -= abs(held[k]) * side_cost
            cur = {"entry_date": dates[k], "entry_slot": SLOT_NAMES[k % 2], "side": np.sign(held[k]),
                   "entry_price": price[k], "gross_pts": 0.0, "costs_usd": abs(held[k]) * side_cost, "rolls": 0,
                   "max_size": abs(held[k])}
    tr = pd.DataFrame(trades, columns=TRADE_COLS_DAILY[:-1])
    tr["pnl_usd"] = tr["gross_pts"] * pv - tr["costs_usd"]
    pnl_by_day = pd.Series(pnl_slot, index=dates).groupby(level=0).sum()
    return tr, pnl_by_day
