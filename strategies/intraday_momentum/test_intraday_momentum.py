"""Тесты S11/S12: знак доходности от вчерашнего закрытия -> сделка в 15:30."""
import pandas as pd

from strategies.intraday_momentum.signals import intraday_momentum
from tests.minute_bars import make_bars


def two_days(day2_1000=101.0, day2_1500=100.0, day2_1530=102.0):
    # День 1: close в 16:00 = 100. День 2: 10:00, 15:00, 15:30 — заданные close.
    d1 = make_bars([(100, 100, 100, 100)] * 2, "2019-05-15 15:59")             # ts 15:59, 16:00
    rows = {"09:31": 100.0, "10:00": day2_1000, "15:00": day2_1500, "15:30": day2_1530, "15:31": 102.0}
    d2 = pd.concat([make_bars([(p, p, p, p)], f"2019-05-16 {t}") for t, p in rows.items()])
    return pd.concat([d1, d2], ignore_index=True)


def signal_row(out, bars):
    hit = out[out["signal"] != 0]
    return [(bars["ts"][i].strftime("%m-%d %H:%M"), int(out["signal"][i])) for i in hit.index]


def test_s11_sign_of_first_half_hour():
    bars = two_days(day2_1000=101.0)
    assert signal_row(intraday_momentum(bars), bars) == [("05-16 15:30", 1)]       # 101 > 100 -> лонг
    bars = two_days(day2_1000=99.0)
    assert signal_row(intraday_momentum(bars), bars) == [("05-16 15:30", -1)]
    assert signal_row(intraday_momentum(bars, long_only=True), bars) == []


def test_s12_rest_of_day_is_same_code():
    bars = two_days(day2_1000=99.0, day2_1530=102.0)
    # S12: r = close(15:30) / close(вчера) − 1 = +2% -> лонг, хотя S11 дал бы шорт
    assert signal_row(intraday_momentum(bars, signal_end="15:30"), bars) == [("05-16 15:30", 1)]


def test_same_sign_filter_and_no_stop():
    bars = two_days(day2_1000=101.0, day2_1500=103.0, day2_1530=102.0)            # r12 < 0, r1 > 0
    assert signal_row(intraday_momentum(bars, second_from="15:00", same_sign=True), bars) == []
    out = intraday_momentum(bars)
    assert out["stop"].isna().all()                                               # сделка без стопа


def test_day_after_holiday_uses_last_nyse_close():
    # 15.05: close 16:00 = 100. 16.05 — «праздник»: ES до 13:00, close 110. 17.05: close 10:00 = 105.
    d1 = make_bars([(100, 100, 100, 100)] * 2, "2019-05-15 15:59")
    hol = make_bars([(110, 110, 110, 110)] * 2, "2019-05-16 12:59")
    rows = {"09:31": 105.0, "10:00": 105.0, "15:30": 105.0, "15:31": 105.0}
    d3 = pd.concat([make_bars([(p, p, p, p)], f"2019-05-17 {t}") for t, p in rows.items()])
    bars = pd.concat([d1, hol, d3], ignore_index=True)
    # Без списка праздников «вчера» = 110 -> 105 < 110 -> шорт
    assert signal_row(intraday_momentum(bars), bars) == [("05-17 15:30", -1)]
    # Со списком «вчера» = 100 (последний обычный день) -> 105 > 100 -> лонг; в сам праздник сигнала нет
    out = intraday_momentum(bars, holidays=["2019-05-16"])
    assert signal_row(out, bars) == [("05-17 15:30", 1)]


def test_threshold_needs_history():
    # σ(r1) за прошлые дни ещё нет (NaN) -> при k > 0 сделки нет
    bars = two_days()
    assert signal_row(intraday_momentum(bars, k=0.5, sigma_days=2), bars) == []
