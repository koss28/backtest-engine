"""Тесты execution_daily.py на днях, посчитанных руками. ES: 1 пт = 50 $, сторона = 3 + 12.5 = 15.5 $."""
import numpy as np
import pandas as pd
import pytest

from execution import ES_COSTS
from execution_daily import run_daily, roll_jumps
from resample import daily_rth
from tests.minute_bars import random_days

NAN = np.nan


def three_days():
    idx = pd.to_datetime(["2019-05-13", "2019-05-14", "2019-05-15"])
    return pd.DataFrame({"open": [100.0, 103, 102], "exec_close": [101.0, 104, 99]}, index=idx)


def positions(pos_open, pos_close, index):
    return pd.DataFrame({"pos_open": pos_open, "pos_close": pos_close}, index=index)


def test_overnight_long_by_hand():
    d = three_days()
    # Покупка на закрытии дня 1 (101), продажа на открытии дня 2 (103): +2 пт
    pos = positions([NAN, 0, NAN], [1, NAN, NAN], d.index)
    trades, pnl = run_daily(d, pos, pd.Series(dtype=float), ES_COSTS)
    t = trades.iloc[0]
    assert len(trades) == 1 and t["entry_slot"] == "close" and t["exit_slot"] == "open"
    assert t["gross_pts"] == 2.0 and t["costs_usd"] == 31.0 and t["pnl_usd"] == 2 * 50 - 31
    assert pnl.sum() == t["pnl_usd"]
    assert pnl.loc["2019-05-13"] == -15.5 and pnl.loc["2019-05-14"] == 100 - 15.5   # PnL — в день движения


def test_roll_jump_removed_and_roll_costs_added():
    d = three_days()
    d.loc["2019-05-14", ["open", "exec_close"]] = [113.0, 114.0]      # новый контракт на 10 пт дороже
    jumps = pd.Series([10.0], index=pd.to_datetime(["2019-05-14"]))
    pos = positions([NAN, 0, NAN], [1, NAN, NAN], d.index)
    t = run_daily(d, pos, jumps, ES_COSTS)[0].iloc[0]
    assert t["gross_pts"] == 2.0                                     # 113 − 101 − 10, а не 12
    assert t["rolls"] == 1 and t["costs_usd"] == 31.0 + 31.0         # перекладка = ещё 2 стороны


def test_flip_and_forced_exit_at_end():
    d = three_days()
    # Лонг с закрытия дня 1, переворот в шорт на закрытии дня 2, данные кончаются — шорт закрыт в 99
    pos = positions([NAN, NAN, NAN], [1, -1, NAN], d.index)
    trades, pnl = run_daily(d, pos, pd.Series(dtype=float), ES_COSTS)
    assert trades["side"].tolist() == [1, -1]
    assert trades["gross_pts"].tolist() == [3.0, 5.0]               # 104 − 101; 104 − 99
    assert trades["exit_date"].iloc[1] == pd.Timestamp("2019-05-15") and trades["exit_slot"].iloc[1] == "close"
    assert pnl.sum() == pytest.approx(trades["pnl_usd"].sum())


def test_no_positions_and_index_check():
    d = three_days()
    trades, pnl = run_daily(d, positions([NAN] * 3, [NAN] * 3, d.index), pd.Series(dtype=float), ES_COSTS)
    assert trades.empty and (pnl == 0).all()
    with pytest.raises(ValueError):
        run_daily(d, positions([NAN] * 2, [NAN] * 2, d.index[:2]), pd.Series(dtype=float), ES_COSTS)


def test_roll_jumps_from_minutes():
    bars = random_days(3, seed=2, roll_on=1)              # день 2 — новый контракт, +10 пт
    j = roll_jumps(bars)
    assert j.index.tolist() == [pd.Timestamp("2019-05-14")]
    assert j.iloc[0] == 10.0                              # open нового = close старого + 10
    d = daily_rth(bars)
    assert d.loc[j.index[0], "roll_day"]                  # совпадает с разметкой sessions
