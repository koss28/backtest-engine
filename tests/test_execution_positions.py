"""Тесты execution_positions.py (режим B) на барах, посчитанных руками."""
import numpy as np
import pandas as pd
import pytest

from execution import ES_COSTS
from execution_positions import simulate_day, run_positions
from tests.minute_bars import make_bars, random_days

NAN = np.nan


def day_of(rows):
    return make_bars(rows, "2019-05-16 10:00")


def flat(n, price=100.0):
    return [(price, price + 0.5, price - 0.5, price)] * n


def run(rows, want, stops=None):
    stops = [NAN] * len(rows) if stops is None else stops
    return simulate_day(day_of(rows), np.array(want, dtype=float), np.array(stops, dtype=float), ES_COSTS)


def test_enter_next_open_exit_on_signal():
    rows = flat(5)
    rows[1] = (101, 101.5, 100.5, 101)          # вход по open бара 1 = 101 + 1 тик
    rows[3] = (104, 104.5, 103.5, 104)          # выход по open бара 3 = 104 − 1 тик
    trades = run(rows, [1, 1, 0, 0, 0])
    assert len(trades) == 1
    assert trades[0]["entry_price"] == 101.25 and trades[0]["exit_price"] == 103.75
    assert trades[0]["exit_reason"] == "signal" and trades[0]["pnl_pts"] == 2.5


def test_flip_and_time_exit():
    trades = run(flat(5), [1, NAN, -1, NAN, NAN])
    assert [t["side"] for t in trades] == [1, -1]
    assert [t["exit_reason"] for t in trades] == ["signal", "time"]
    assert trades[1]["entry_bar_ts"] == trades[0]["exit_bar_ts"]        # переворот по одному open


def test_stop_then_wait_for_new_signal():
    rows = flat(8)
    rows[2] = (100, 100.5, 98, 99)              # low 98 <= стоп 99 -> выход 99 − 1 тик
    want = [1, 1, 1, 1, 0, 1, 1, 1]             # после стопа желаемая всё ещё 1 -> не входим до смены
    stops = [99, 99, 99, 99, NAN, 99, 99, 99]
    trades = run(rows, want, stops)
    assert [t["exit_reason"] for t in trades] == ["stop", "time"]
    assert trades[0]["exit_price"] == 98.75
    assert trades[1]["entry_bar_ts"] == day_of(rows)["ts"].iloc[6]      # снова вход после 0 -> 1


def test_gap_through_stop_and_no_entry_beyond_stop():
    rows = flat(5)
    rows[3] = (97, 97.5, 96.5, 97)              # открылся под стопом 99 -> выход по open − 1 тик
    trades = run(rows, [1] * 5, [99] * 5)
    assert trades[0]["exit_reason"] == "stop_gap" and trades[0]["exit_price"] == 96.75
    assert run(flat(4), [1] * 4, [100.5] * 4) == []                    # open 100 уже под стопом


def test_run_positions_skips_and_exit_at():
    bars = random_days(3, roll_on=1)            # день 2 — ролл
    sig = pd.DataFrame({"position": NAN}, index=bars.index)
    sig.loc[bars["session"] == "RTH", "position"] = 1
    trades, skipped = run_positions(bars, sig, dict(ES_COSTS, exit_at="15:00"), excluded_days=["2019-05-15"])
    assert skipped["reason"].tolist() == ["roll_day", "excluded"]
    assert len(trades) == 1 and trades["exit_reason"].iloc[0] == "time"
    assert trades["exit_bar_ts"].iloc[0].strftime("%H:%M") == "15:01"
    assert trades["pnl_usd"].iloc[0] == trades["pnl_pts"].iloc[0] * 50 - 6
    with pytest.raises(ValueError):
        run_positions(bars, sig.iloc[1:], ES_COSTS)


def test_random_positions_lose_costs_and_lookahead_wins():
    bars = random_days(30, seed=5)
    rng = np.random.default_rng(7)
    rth = bars["session"] == "RTH"
    # Случайная позиция меняется раз в ~30 минут
    rand = pd.Series(NAN, index=bars.index)
    change = rth & (rng.random(len(bars)) < 1 / 30)
    rand[change] = rng.choice([-1, 1], size=change.sum())
    trades, _ = run_positions(bars, pd.DataFrame({"position": rand}), ES_COSTS)
    mean, se = trades["pnl_usd"].mean(), trades["pnl_usd"].std() / np.sqrt(len(trades))
    assert abs(mean + 31) < 3 * se                                     # ≈ −31 $ издержек
    # Подглядывание: позиция = знак СЛЕДУЮЩЕГО движения open -> open — должна «выигрывать»
    peek = np.sign(bars["open"].shift(-2) - bars["open"].shift(-1)).where(rth)
    pt, _ = run_positions(bars, pd.DataFrame({"position": peek}), dict(ES_COSTS, commission_per_side=0,
                                                                         slippage_ticks=0))
    assert pt["pnl_pts"].sum() > 100
