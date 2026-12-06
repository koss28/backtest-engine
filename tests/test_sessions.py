"""Тесты модуля sessions.py на маленьких наборах, посчитанных руками."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import BAR_COLS, save_bars
from sessions import trade_date, session, roll_days, add_sessions, load_sessions

NY = "America/New_York"


def make_bars(times, ids=None):
    """Бары целевого формата: times — часы NY (конец минуты), цены простые."""
    n = len(times)
    if ids is None:
        ids = [736] * n
    ts = pd.Series([pd.Timestamp(t, tz=NY) for t in times])
    return pd.DataFrame({
        "ts": ts,
        "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5,
        "volume": 10, "instrument_id": ids,
    })[BAR_COLS]


def day(text):
    return pd.Timestamp(text)


def test_session_and_trade_date_boundaries():
    # Четверг 2019-05-16, ts = КОНЕЦ минуты
    times = ["2019-05-16 09:30", "2019-05-16 09:31", "2019-05-16 16:00", "2019-05-16 16:01",
             "2019-05-16 17:01", "2019-05-16 18:00", "2019-05-16 18:01"]
    bars = make_bars(times)
    assert session(bars["ts"]).tolist() == ["ETH", "RTH", "RTH", "ETH", "ETH", "ETH", "ETH"]
    # 17:01 и 18:00 — бары паузы, текущий день; 18:01 — уже пятница
    assert trade_date(bars["ts"]).tolist() == [day("2019-05-16")] * 6 + [day("2019-05-17")]


def test_trade_date_sunday_evening_and_dst():
    # Вс вечер -> пн; в т.ч. воскресенье перевода часов (2019-11-03, уже -05:00)
    bars = make_bars(["2019-11-01 17:00", "2019-11-03 18:01", "2019-11-04 09:31"])
    assert bars["ts"].dt.strftime("%z").tolist() == ["-0400", "-0500", "-0500"]
    assert trade_date(bars["ts"]).tolist() == [day("2019-11-01"), day("2019-11-04"), day("2019-11-04")]


def test_trade_date_sunday_pause_bar_goes_to_monday():
    # Реальный бар паузы: вс 2018-08-05, ts 18:00 (минута 17:59–18:00) -> пн, а не вс
    bars = make_bars(["2018-08-05 18:00", "2018-08-05 18:01"])
    assert trade_date(bars["ts"]).tolist() == [day("2018-08-06"), day("2018-08-06")]


def roll_sample():
    # Июнь 2019: экспирация пт 21.06, смена контракта вт 18.06 в 20:00 NY (бар ts 20:01)
    times = ["2019-06-13 10:00", "2019-06-14 10:00", "2019-06-17 10:00", "2019-06-18 10:00",
             "2019-06-18 20:00", "2019-06-18 20:01", "2019-06-19 10:00", "2019-06-20 10:00"]
    ids = [1, 1, 1, 1, 1, 2, 2, 2]
    return make_bars(times, ids)


def test_roll_days_single_wednesday():
    bars = roll_sample()
    tdate = trade_date(bars["ts"])
    assert list(roll_days(bars["instrument_id"], tdate)) == [day("2019-06-19")]


def test_add_sessions_roll_flags_skip_weekend():
    out = add_sessions(roll_sample())
    # день ролла — среда 19.06: в него входят и старый (вт 20:00), и новый контракт
    assert out["roll_day"].tolist() == [False, False, False, False, True, True, True, False]
    # окно — 3 торговых дня до ролла: пт 14, пн 17, вт 18 (выходные не считаются)
    assert out["roll_window"].tolist() == [False, True, True, True, False, False, False, False]


def test_add_sessions_keeps_rows_and_order():
    bars = roll_sample()
    out = add_sessions(bars)
    assert list(out.columns) == BAR_COLS + ["trade_date", "session", "roll_day", "roll_window"]
    pd.testing.assert_frame_equal(out[BAR_COLS], bars)   # те же строки, тот же порядок
    assert "trade_date" not in bars.columns               # вход не изменён


def test_load_sessions_from_parquet(tmp_path):
    path = tmp_path / "bars.parquet"
    save_bars(roll_sample(), path)
    out = load_sessions(path)
    assert len(out) == 8
    assert out["roll_day"].sum() == 3
