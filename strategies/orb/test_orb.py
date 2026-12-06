"""Тесты strategies/orb/signals.py на маленьких наборах, посчитанных руками (N = 3 минуты для краткости).
Пути к src и корню проекта задаёт pytest.ini (pythonpath)."""
import pandas as pd
import pytest

from sessions import add_sessions
from strategies.orb.signals import orb, hhmm_to_minute

NY = "America/New_York"


def make_day(rows):
    """rows: (дата время NY = КОНЕЦ минуты, high, low, close). open = close, разметка — add_sessions."""
    bars = pd.DataFrame({
        "ts": [pd.Timestamp(r[0], tz=NY) for r in rows],
        "open": [r[3] for r in rows],
        "high": [r[1] for r in rows],
        "low": [r[2] for r in rows],
        "close": [r[3] for r in rows],
        "volume": 10,
        "instrument_id": 736,
    })
    return add_sessions(bars)


def base_rows(d="2019-05-16"):
    # Диапазон N=3: бары ts 9:31, 9:32, 9:33 -> high 102, low 98
    return [
        (f"{d} 09:30", 150.0, 50.0, 100.0),    # премаркет (минута 9:29–9:30) — в диапазон НЕ входит
        (f"{d} 09:31", 101.0, 99.0, 100.0),
        (f"{d} 09:32", 102.0, 99.5, 101.0),
        (f"{d} 09:33", 101.5, 98.0, 99.0),
        (f"{d} 09:34", 103.0, 100.0, 101.75),  # касание выше 102, но close внутри — не сигнал
        (f"{d} 09:35", 103.0, 101.0, 102.25),  # close > 102 — ЛОНГ, стоп 98
        (f"{d} 09:36", 100.0, 96.0, 97.0),     # close < 98 — второй пробой, игнорируем
    ]


def test_orb_first_long_break_by_close():
    out = orb(make_day(base_rows()), minutes=3)
    assert out["signal"].tolist() == [0, 0, 0, 0, 0, 1, 0]
    assert out["stop"].iloc[5] == 98.0
    assert out["stop"].isna().sum() == 6


def test_orb_short_break():
    rows = base_rows()[:4] + [("2019-05-16 09:34", 99.0, 97.0, 97.75)]   # close < 98
    out = orb(make_day(rows), minutes=3)
    assert out["signal"].tolist() == [0, 0, 0, 0, -1]
    assert out["stop"].iloc[4] == 102.0


def test_orb_range_ignores_future_bars():
    # Look-ahead: меняем бар ПОСЛЕ сигнала — сигнал и стоп не должны измениться
    rows = base_rows()
    rows[6] = ("2019-05-16 09:36", 500.0, 1.0, 97.0)
    pd.testing.assert_frame_equal(orb(make_day(rows), minutes=3), orb(make_day(base_rows()), minutes=3))


def test_orb_last_signal_time():
    rows = base_rows()[:4] + [("2019-05-16 15:31", 104.0, 101.0, 103.0)]
    assert orb(make_day(rows), minutes=3)["signal"].sum() == 0              # 15:31 > 15:30
    rows[-1] = ("2019-05-16 15:30", 104.0, 101.0, 103.0)
    assert orb(make_day(rows), minutes=3)["signal"].tolist()[-1] == 1     # 15:30 — ещё можно


def test_orb_days_independent_and_day_without_rth():
    eth_only = [("2019-05-17 03:00", 200.0, 1.0, 100.0)]                   # пт: только ночь, RTH нет
    rows = base_rows("2019-05-16") + eth_only + base_rows("2019-05-20")
    out = orb(make_day(rows), minutes=3)
    assert out["signal"].tolist() == [0, 0, 0, 0, 0, 1, 0] + [0] + [0, 0, 0, 0, 0, 1, 0]


def test_orb_rejects_unsorted():
    rows = base_rows()
    rows[5], rows[6] = rows[6], rows[5]
    bars = make_day(rows)
    with pytest.raises(ValueError, match="не по времени"):
        orb(bars, minutes=3)


def test_hhmm_to_minute():
    assert hhmm_to_minute("15:30") == 930
    assert hhmm_to_minute("09:45") == 585
