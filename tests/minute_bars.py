"""Общие тестовые данные: маленькие наборы минутных баров в целевом формате + разметка сессий.
Не тест (pytest не собирает: имя без test_). Импорт: from tests.minute_bars import ...
"""
import numpy as np
import pandas as pd

from sessions import add_sessions

NY = "America/New_York"


def make_bars(rows, start, instrument_id=736):
    """rows: (open, high, low, close); ts идут подряд по минуте от start (КОНЕЦ минуты, NY)."""
    t0 = pd.Timestamp(start, tz=NY)
    bars = pd.DataFrame({
        "ts": [t0 + pd.Timedelta(minutes=i) for i in range(len(rows))],
        "open": [float(r[0]) for r in rows],
        "high": [float(r[1]) for r in rows],
        "low": [float(r[2]) for r in rows],
        "close": [float(r[3]) for r in rows],
        "volume": 10,
        "instrument_id": instrument_id,
    })
    return add_sessions(bars)


def random_days(n_days, seed=0, start="2019-05-13", eth_minutes=30, roll_on=None):
    """n_days будних дней случайного блуждания: eth_minutes баров ETH до 9:30 + 390 баров RTH.

    Цены кратны тику 0.25. roll_on — номер дня, с которого instrument_id меняется (+ скачок 10 пт).
    """
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, periods=n_days)
    frames, price = [], 2800.0
    for k, d in enumerate(days):
        if roll_on is not None and k == roll_on:
            price += 10.0                                   # скачок склейки без корректировки
        n = eth_minutes + 390
        t0 = pd.Timestamp(d, tz=NY) + pd.Timedelta(hours=9, minutes=31 - eth_minutes)
        steps = rng.integers(-4, 5, size=n) * 0.25
        close = price + np.cumsum(steps)
        open_ = np.concatenate([[price], close[:-1]])
        high = np.maximum(open_, close) + rng.integers(0, 3, size=n) * 0.25
        low = np.minimum(open_, close) - rng.integers(0, 3, size=n) * 0.25
        frames.append(pd.DataFrame({
            "ts": t0 + pd.to_timedelta(np.arange(n), unit="min"),
            "open": open_, "high": high, "low": low, "close": close,
            "volume": rng.integers(1, 100, size=n),
            "instrument_id": 1 if roll_on is None or k < roll_on else 2,
        }))
        price = close[-1]
    return add_sessions(pd.concat(frames, ignore_index=True))


def make_daily(closes, start="2019-01-01", highs=None, lows=None, **extra):
    """Дневные бары в формате resample.daily_rth по будним дням от start: sig_close = closes.

    highs/lows — sig_high/sig_low (по умолчанию close ± 1); extra — любые доп. колонки (например vix_close).
    """
    idx = pd.bdate_range(start, periods=len(closes))
    c = pd.Series(closes, index=idx, dtype=float)
    out = pd.DataFrame({"open": c, "sig_close": c, "exec_close": c,
                        "sig_high": c + 1 if highs is None else highs,
                        "sig_low": c - 1 if lows is None else lows}, index=idx)
    for name, values in extra.items():
        out[name] = list(values)
    return out
