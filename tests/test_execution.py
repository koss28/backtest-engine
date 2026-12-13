"""Тесты execution.py: сделки, посчитанные руками. ES: 1 тик = 0.25 пт, 1 пт = 50 $, комиссия 3 $ на сторону."""
import pandas as pd
import pytest

from execution import simulate_trade, ES_COSTS

NY = "America/New_York"


def make_day(rows, start="2019-05-16 15:55"):
    """rows: (open, high, low, close); ts идут по минуте от start. Последняя строка — бар выхода по времени."""
    t0 = pd.Timestamp(start, tz=NY)
    return pd.DataFrame({
        "ts": [t0 + pd.Timedelta(minutes=i) for i in range(len(rows))],
        "open": [r[0] for r in rows],
        "high": [r[1] for r in rows],
        "low": [r[2] for r in rows],
        "close": [r[3] for r in rows],
    })


def test_long_exit_by_time():
    day = make_day([
        (99, 100, 98, 99.5),      # 0: сигнальный бар
        (100, 101, 99, 100.5),    # 1: вход по open 100 + 1 тик = 100.25
        (101, 103, 100, 102),     # 2
        (105, 106, 104, 105.5),   # 3: последний бар -> выход по open 105 − 1 тик = 104.75
    ])
    t = simulate_trade(day, 0, 1, 95.0, ES_COSTS)
    assert t["entry_price"] == 100.25
    assert t["exit_price"] == 104.75
    assert t["exit_reason"] == "time"
    assert t["pnl_pts"] == 4.5
    assert t["pnl_usd"] == 4.5 * 50 - 6                 # 219
    assert t["risk_pts"] == 5.25                        # |100.25 − 95|, а не размер диапазона
    assert t["pnl_r"] == pytest.approx(219 / 262.5)
    assert t["entry_bar_ts"] == day["ts"][1] and t["exit_bar_ts"] == day["ts"][3]


def test_long_stop_inside_bar():
    day = make_day([(99, 100, 98, 99.5), (100, 101, 99, 100.5), (99, 99.5, 94.5, 95), (96, 97, 95, 96)])
    t = simulate_trade(day, 0, 1, 95.0, ES_COSTS)
    assert (t["exit_reason"], t["exit_price"]) == ("stop", 94.75)   # стоп 95 − 1 тик
    assert t["pnl_usd"] == (94.75 - 100.25) * 50 - 6                # −281


def test_stop_on_entry_bar():
    # Бар входа сам доходит до стопа: вход по open, весь бар после входа -> стоп считается
    day = make_day([(99, 100, 98, 99.5), (100, 100.5, 94, 95), (96, 97, 95, 96)])
    t = simulate_trade(day, 0, 1, 95.0, ES_COSTS)
    assert t["exit_reason"] == "stop" and t["exit_bar_ts"] == day["ts"][1]


def test_short_gap_through_stop():
    day = make_day([(101, 102, 100, 100.5), (100, 101, 99, 100), (106, 107, 105.5, 106.5), (106, 107, 105, 106)])
    t = simulate_trade(day, 0, -1, 105.0, ES_COSTS)
    assert t["entry_price"] == 99.75                                 # шорт: 100 − 1 тик
    assert (t["exit_reason"], t["exit_price"]) == ("stop_gap", 106.25)  # open 106 + 1 тик, а не стоп 105
    assert t["pnl_usd"] == -(106.25 - 99.75) * 50 - 6                # −331


def test_gap_on_last_bar_is_stop_gap():
    day = make_day([(99, 100, 98, 99.5), (100, 101, 99, 100.5), (94, 95, 93, 94)])
    t = simulate_trade(day, 0, 1, 95.0, ES_COSTS)
    assert (t["exit_reason"], t["exit_price"]) == ("stop_gap", 93.75)


def test_no_trade_entry_beyond_stop_or_no_time():
    day = make_day([(99, 100, 98, 99.5), (94, 95, 93, 94.5), (96, 97, 95, 96)])
    assert simulate_trade(day, 0, 1, 95.0, ES_COSTS) is None        # open 94 уже ниже стопа 95
    day = make_day([(99, 100, 98, 99.5), (100, 101, 99, 100.5), (101, 102, 100, 101)])
    assert simulate_trade(day, 1, 1, 95.0, ES_COSTS) is None        # вход был бы на последнем баре


# ----- Часть Б: run_trades -----
import numpy as np
from execution import run_trades, TRADE_COLS


def make_bars(days, n_bars, closes=None):
    """Бары с разметкой: на каждый день n_bars баров RTH с ts 9:31, 9:32, ... + один бар ETH 18:00 накануне.
    closes — массив (дни × бары) цен close; open = close предыдущего бара (без гэпов)."""
    rows = []
    for d_i, d in enumerate(days):
        d = pd.Timestamp(d)
        rows.append({"ts": pd.Timestamp(d - pd.Timedelta(days=1)).tz_localize(NY) + pd.Timedelta(hours=18),
                     "trade_date": d, "session": "ETH", "close": 100.0})
        for i in range(n_bars):
            close = 100.0 if closes is None else float(closes[d_i][i])
            rows.append({"ts": d.tz_localize(NY) + pd.Timedelta(hours=9, minutes=31 + i),
                         "trade_date": d, "session": "RTH", "close": close})
    bars = pd.DataFrame(rows)
    bars["open"] = bars["close"].shift(1).fillna(bars["close"])
    bars["high"] = bars[["open", "close"]].max(axis=1)
    bars["low"] = bars[["open", "close"]].min(axis=1)
    bars["roll_day"] = False
    bars["roll_window"] = False
    return bars


def empty_sig(bars):
    return pd.DataFrame({"signal": 0, "stop": np.nan}, index=bars.index)


def at(bars, day, hhmm):
    """Индекс бара с ts = day hhmm (NY)."""
    return bars.index[bars["ts"] == pd.Timestamp(f"{day} {hhmm}", tz=NY)][0]


def test_run_trades_skips_roll_excluded_and_no_entry():
    days = ["2019-06-17", "2019-06-18", "2019-06-19", "2019-06-20"]
    bars = make_bars(days, 5)                        # 9:31 ... 9:35, цена стоит на 100
    bars.loc[bars["trade_date"] == pd.Timestamp("2019-06-19"), "roll_day"] = True
    bars.loc[bars["trade_date"] == pd.Timestamp("2019-06-18"), "roll_window"] = True
    sig = empty_sig(bars)
    for d in days:
        sig.loc[at(bars, d, "09:32"), ["signal", "stop"]] = [1, 98.0]
    sig.loc[at(bars, "2019-06-20", "09:32"), "stop"] = 100.0     # вход 100 — уже на стопе -> no_entry
    trades, skipped = run_trades(bars, sig, ES_COSTS, excluded_days=["2019-06-17"])
    assert list(trades.columns) == TRADE_COLS
    assert trades["trade_date"].tolist() == [pd.Timestamp("2019-06-18")]
    assert trades["roll_window"].tolist() == [True]
    assert trades["exit_reason"].tolist() == ["time"]
    assert trades["pnl_usd"].tolist() == [-0.5 * 50 - 6]        # цена стоит: только издержки = −31
    assert skipped.set_index("trade_date")["reason"].to_dict() == {
        pd.Timestamp("2019-06-17"): "excluded", pd.Timestamp("2019-06-19"): "roll_day",
        pd.Timestamp("2019-06-20"): "no_entry"}


def test_run_trades_rejects_bad_signals():
    bars = make_bars(["2019-06-17"], 5)
    sig = empty_sig(bars)
    with pytest.raises(ValueError, match="индекс"):
        run_trades(bars, sig.iloc[1:], ES_COSTS)
    eth = sig.copy()
    eth.loc[bars.index[0], ["signal", "stop"]] = [1, 98.0]      # бар 0 — ETH
    with pytest.raises(ValueError, match="вне RTH"):
        run_trades(bars, eth, ES_COSTS)
    two = sig.copy()
    two.loc[bars.index[1:3], ["signal", "stop"]] = [1, 98.0]
    with pytest.raises(ValueError, match="больше одного"):
        run_trades(bars, two, ES_COSTS)


# ----- Проверки честности движка на случайном блуждании -----
N_DAYS, N_BARS = 600, 60


def random_walk_bars(seed):
    # Шаг цены за минуту: −1 тик, 0 или +1 тик с равной вероятностью. Будущее непредсказуемо:
    # ни одна стратегия не может заработать, средняя сделка должна быть ≈ −издержки (−31 $).
    rng = np.random.default_rng(seed)
    steps = rng.choice([-0.25, 0.0, 0.25], size=(N_DAYS, N_BARS))
    closes = 100.0 + np.cumsum(steps, axis=1)
    days = pd.bdate_range("2019-01-02", periods=N_DAYS)
    return make_bars(days, N_BARS, closes), rng


def signals_at(bars, rng, side_of, lag=0, stop_pts=2.0):
    """По сигналу в день на случайном баре RTH k (5..45). Направление = side_of(closes дня, k).
    lag > 0 ставит сигнал на lag баров РАНЬШЕ — то есть сигнал «знает» будущее (look-ahead)."""
    sig = empty_sig(bars)
    rth = bars[bars["session"] == "RTH"]
    for _, day_bars in rth.groupby("trade_date"):
        closes = day_bars["close"].to_numpy()
        k = int(rng.integers(5, 45))
        side = side_of(closes, k)
        if side == 0:
            continue
        i = day_bars.index[k - lag]
        sig.loc[i, ["signal", "stop"]] = [side, closes[k - lag] - side * stop_pts]
    return sig


def mean_and_se(trades):
    x = trades["pnl_usd"]
    return x.mean(), x.std() / np.sqrt(len(x))


def test_random_signals_lose_only_costs():
    bars, rng = random_walk_bars(seed=1)
    sig = signals_at(bars, rng, lambda c, k: int(rng.choice([-1, 1])))
    trades, _ = run_trades(bars, sig, ES_COSTS)
    mean, se = mean_and_se(trades)
    assert len(trades) > 500
    assert abs(mean - (-31.0)) < 3 * se            # ≈ −31 $ в пределах случайного разброса


def test_honest_momentum_has_no_edge_but_lookahead_does():
    # Честно: направление последних 5 баров ДО сигнала. Подглядывание: направление следующих 5 баров,
    # а сигнал поставлен на 5 баров раньше (lag=5) — как если бы shift сделали не в ту сторону.
    bars, rng = random_walk_bars(seed=2)
    honest = signals_at(bars, rng, lambda c, k: int(np.sign(c[k] - c[k - 5])))
    peek = signals_at(bars, rng, lambda c, k: int(np.sign(c[k] - c[k - 5])), lag=5)
    m_honest, se_honest = mean_and_se(run_trades(bars, honest, ES_COSTS)[0])
    m_peek, se_peek = mean_and_se(run_trades(bars, peek, ES_COSTS)[0])
    assert abs(m_honest - (-31.0)) < 3 * se_honest   # честный сигнал: только издержки
    assert m_peek - m_honest > 4 * np.hypot(se_honest, se_peek)   # look-ahead резко «улучшает» — движок это видит


def test_open_exactly_at_stop_is_plain_stop():
    # Бар открылся РОВНО на стопе 95 — это не гэп: выход по стопу − 1 тик с причиной "stop"
    day = make_day([(99, 100, 98, 99.5), (100, 101, 99, 100.5), (95, 96, 94.5, 95.5), (96, 97, 95, 96)])
    t = simulate_trade(day, 0, 1, 95.0, ES_COSTS)
    assert (t["exit_reason"], t["exit_price"]) == ("stop", 94.75)


# ----- Часть В: цель, сделка без стопа, время выхода (режим A для стратегий S10–S17) -----
import numpy as np

from execution import cut_at
from tests.minute_bars import make_bars as make_rth_bars


def test_target_r_hit_needs_one_tick_through():
    day = make_day([
        (99, 100, 98, 99.5),          # 0: сигнал
        (100, 101, 99.5, 100.5),      # 1: вход 100.25; стоп 99.25 -> R = 1; цель 2R = 102.25
        (101, 102.25, 100, 102),      # 2: high = цели ровно — касание, НЕ исполнение
        (102, 102.5, 101.5, 102),     # 3: high 102.5 >= 102.25 + 0.25 -> цель по 102.25
        (103, 104, 102, 103),         # 4: последний бар
    ])
    t = simulate_trade(day, 0, 1, 99.25, dict(ES_COSTS, target_r=2))
    assert t["target"] == 102.25 and t["exit_reason"] == "target" and t["exit_price"] == 102.25
    assert t["exit_bar_ts"] == day["ts"][3]
    assert t["pnl_pts"] == 2.0 and t["pnl_usd"] == 2.0 * 50 - 6


def test_stop_and_target_in_one_bar_stop_first():
    day = make_day([(99, 100, 98, 99.5), (100, 101, 99, 100.5), (100, 110, 90, 100), (100, 101, 99, 100)])
    t = simulate_trade(day, 0, 1, 99.25, dict(ES_COSTS, target_r=2))
    assert t["exit_reason"] == "stop" and t["exit_price"] == 99.0          # стоп 99.25 − 1 тик


def test_short_target_gap_and_price_target():
    day = make_day([(101, 102, 100, 101), (100, 100.5, 99.5, 100), (95, 96, 94, 95), (94, 95, 93, 94)])
    t = simulate_trade(day, 0, -1, 103.0, ES_COSTS, target=97.0)
    assert t["exit_reason"] == "target_gap" and t["exit_price"] == 95.0     # open ниже цели — лучше цели
    assert t["pnl_pts"] == 99.75 - 95.0


def test_no_stop_exit_by_time_and_target_reached_before_entry():
    day = make_day([(99, 100, 98, 99.5), (100, 101, 50, 100.5), (101, 102, 100, 101), (105, 106, 104, 105)])
    t = simulate_trade(day, 0, 1, np.nan, ES_COSTS)
    assert t["exit_reason"] == "time" and t["exit_price"] == 104.75         # low 50 ничего не значит без стопа
    assert np.isnan(t["risk_pts"]) and np.isnan(t["pnl_r"])
    assert simulate_trade(day, 0, 1, np.nan, ES_COSTS, target=100.0) is None   # open 100 уже на цели


def test_cut_at_uses_first_real_bar_after_exit_time():
    day = make_day([(1, 1, 1, 1)] * 6, start="2019-05-16 15:53")          # ts 15:53 … 15:58
    assert cut_at(day, "15:55")["ts"].iloc[-1] == day["ts"][3]           # ts 15:56: open = 15:55:00
    no_1556 = day.drop(index=3)
    assert cut_at(no_1556, "15:55")["ts"].iloc[-1] == day["ts"][4]       # нет 15:56 -> первый реальный бар позже
    assert len(cut_at(day, "16:30")) == 6                               # день кончился раньше


def test_run_trades_exit_at_and_signal_after_exit_time():
    rows = [(100, 100.5, 99.5, 100)] * 6
    bars = make_rth_bars(rows, "2019-05-16 15:53")                            # ts 15:53 … 15:58, RTH
    sig = pd.DataFrame({"signal": 0, "stop": np.nan}, index=bars.index)
    sig.loc[0, "signal"] = 1                                              # сигнал в 15:53
    trades, _ = run_trades(bars, sig, dict(ES_COSTS, exit_at="15:55"))
    assert trades["exit_bar_ts"].iloc[0] == bars["ts"][3] and trades["exit_reason"].iloc[0] == "time"
    late = sig.copy()
    late.loc[0, "signal"], late.loc[4, "signal"] = 0, 1                   # сигнал в 15:57 — после выхода
    trades, skipped = run_trades(bars, late, dict(ES_COSTS, exit_at="15:55"))
    assert trades.empty and skipped["reason"].tolist() == ["after_exit_time"]
