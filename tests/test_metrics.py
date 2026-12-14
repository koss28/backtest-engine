"""Тесты metrics.py: всё посчитано руками на 5 сделках."""
import numpy as np
import pandas as pd
import pytest

from metrics import equity, max_drawdown, summary, by_group

NY = "America/New_York"


def make_trades(pnl, pnl_r=None, dates=None, sides=None):
    """Сделки с нужными metrics колонками; exit_bar_ts — 15:59 подряд идущих дней."""
    n = len(pnl)
    if dates is None:
        dates = pd.date_range("2019-05-13", periods=n, freq="D")
    dates = pd.to_datetime(dates)
    return pd.DataFrame({
        "trade_date": dates,
        "side": sides if sides is not None else [1] * n,
        "exit_bar_ts": [pd.Timestamp(d.date().isoformat() + " 16:00", tz=NY) for d in dates],
        "pnl_usd": [float(x) for x in pnl],
        "pnl_r": pnl_r if pnl_r is not None else [np.nan] * n,
    })


def test_summary_by_hand():
    s = summary(make_trades([100, -50, 200, -150, 50]))
    assert s["n_trades"] == 5
    assert s["total_usd"] == 150
    assert s["win_rate"] == 0.6                    # 3 из 5
    assert s["avg_usd"] == 30
    assert s["median_usd"] == 50
    assert s["avg_win_usd"] == pytest.approx(350 / 3)
    assert s["avg_loss_usd"] == -100
    assert s["profit_factor"] == 1.75              # 350 / 200
    # кривая 0, 100, 50, 250, 100, 150 -> пик 250, дно 100
    assert s["max_dd_usd"] == -150
    # std: отклонения 70, -80, 170, -180, 20 -> сумма квадратов 73000 / 4 = 18250
    assert s["t_stat"] == pytest.approx(30 / np.sqrt(18250) * np.sqrt(5))
    assert np.isnan(s["avg_r"])                    # стопов нет


def test_drawdown_counts_from_zero():
    eq = equity(make_trades([-100, 50]))
    assert eq.tolist() == [0, -100, -50]
    assert max_drawdown(eq) == -100                # без точки 0 было бы 0


def test_unsorted_trades_give_same_curve():
    t = make_trades([100, -50, 200])
    shuffled = t.iloc[[2, 0, 1]]
    assert equity(shuffled).tolist() == [0, 100, 50, 250]


def test_all_wins_and_r_only_when_all_have_stop():
    s = summary(make_trades([100, 50], pnl_r=[1.0, 0.5]))
    assert s["profit_factor"] == np.inf
    assert np.isnan(s["avg_loss_usd"])
    assert s["avg_r"] == 0.75
    mixed = summary(make_trades([100, -50], pnl_r=[1.0, np.nan]))
    assert np.isnan(mixed["avg_r"])                # mean() дал бы 1.0 по одной сделке


def test_all_losses_single_trade_and_empty():
    s = summary(make_trades([-80]))
    assert s["profit_factor"] == 0
    assert np.isnan(s["avg_win_usd"]) and np.isnan(s["t_stat"])   # 1 сделка: разброса нет
    empty = summary(make_trades([]))
    assert empty.to_dict() == {"n_trades": 0}


def test_skipped_counted_by_reason():
    skipped = pd.DataFrame({"trade_date": pd.to_datetime(["2019-05-20", "2019-05-21", "2019-05-22"]),
                            "reason": ["no_entry", "excluded", "no_entry"]})
    s = summary(make_trades([100]), skipped)
    assert s["skipped_no_entry"] == 2 and s["skipped_excluded"] == 1


def test_by_year_and_by_side():
    t = make_trades([100, -50, 200], dates=["2019-12-30", "2019-12-31", "2020-01-02"], sides=[1, -1, 1])
    y = by_group(t, "year")
    assert y.columns.tolist() == [2019, 2020]
    assert y.loc["total_usd", 2019] == 50 and y.loc["total_usd", 2020] == 200
    assert y.loc["max_dd_usd", 2020] == 0          # просадка внутри года — от 0
    s = by_group(t, "side")
    assert s.loc["n_trades", 1] == 2 and s.loc["total_usd", -1] == -50
