"""Тесты resample.py: окна по меткам КОНЦА минуты, пропущенные минуты, дневные бары «на 15:59»."""
import pandas as pd

from resample import resample_rth, place_on_minutes, daily_rth
from tests.minute_bars import make_bars, random_days, NY


def five_minutes():
    # ETH-бар ts 9:30 + 6 баров RTH (9:31…9:36). Окно 1 = ts 9:31…9:35, окно 2 = ts 9:36.
    rows = [(90, 200, 1, 95),                                # ts 9:30 — ETH, в RTH-бары не входит
            (100, 101, 99, 100.5), (100.5, 102, 100, 101), (101, 101.5, 98, 99),
            (99, 100, 97, 98), (98, 99, 97.5, 98.5), (98.5, 103, 98, 102)]
    return make_bars(rows, "2019-05-16 09:30")


def test_resample_windows_by_bar_end():
    out = resample_rth(five_minutes(), 5)
    assert out["ts"].tolist() == [pd.Timestamp("2019-05-16 09:35", tz=NY), pd.Timestamp("2019-05-16 09:40", tz=NY)]
    first = out.iloc[0]
    assert (first["open"], first["high"], first["low"], first["close"]) == (100, 102, 97, 98.5)
    assert first["n_bars"] == 5 and first["volume"] == 50
    assert out.iloc[1]["n_bars"] == 1                       # окно 9:40 неполное — данные кончились


def test_resample_missing_minute_last_ts():
    bars = five_minutes().drop(index=5).reset_index(drop=True)   # нет минуты ts 9:35
    out = resample_rth(bars, 5)
    assert out.iloc[0]["ts"] == pd.Timestamp("2019-05-16 09:35", tz=NY)       # метка окна та же
    assert out.iloc[0]["last_ts"] == pd.Timestamp("2019-05-16 09:34", tz=NY)  # реальная последняя минута
    assert out.iloc[0]["close"] == 98                                         # close минуты 9:34


def test_place_on_minutes_uses_last_real_minute():
    bars = five_minutes().drop(index=5).reset_index(drop=True)
    coarse = resample_rth(bars, 5)
    coarse["signal"] = [1, 0]
    coarse["stop"] = [97.0, None]
    out = place_on_minutes(bars, coarse, ["signal", "stop"])
    assert out["signal"].tolist() == [0, 0, 0, 0, 1, 0]           # сигнал на минуте ts 9:34
    assert out["stop"].iloc[4] == 97.0 and out["stop"].isna().sum() == 5
    assert out.index.equals(bars.index)


def test_daily_rth_signal_and_exec_columns():
    bars = random_days(2, seed=1)
    d = daily_rth(bars)
    assert len(d) == 2
    day = bars[(bars["trade_date"] == d.index[0]) & (bars["session"] == "RTH")]
    assert d["open"].iloc[0] == day["open"].iloc[0]          # open бара ts 9:31 (= цена 9:30:00)
    assert d["close"].iloc[0] == day["close"].iloc[-1]       # close бара ts 16:00
    assert d["sig_close"].iloc[0] == day["close"].iloc[-2]   # close бара ts 15:59
    assert d["exec_close"].iloc[0] == day["open"].iloc[-1]   # open бара ts 16:00 (заявка 15:59:00)
    assert d["sig_high"].iloc[0] == day["high"].iloc[:-1].max()
    assert d["n_rth"].iloc[0] == 390
    assert d["last_ts"].iloc[0].strftime("%H:%M") == "16:00"


def test_resample_30m_full_day():
    out = resample_rth(random_days(1), 30)
    assert len(out) == 13 and (out["n_bars"] == 30).all()
    assert out["ts"].iloc[-1].strftime("%H:%M") == "16:00"
