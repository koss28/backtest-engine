"""Тесты модуля data.py на маленьких наборах, посчитанных руками."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import check_format, minute_profile, session_starts, start_time_changes
from data import read_raw_csv, parse_ts_event
from data import count_bars_at_ny_minutes, bars_between_ny
from data import recon_trade_date, bars_per_day, gaps_report, duplicates_count
from data import roll_points, jumps_at_utc_time, third_friday, roll_flags


def make_sample():
    # 5 строк. Специально заложенные ошибки:
    #   строка 1: open = 2412.10 (не кратно 0.25)
    #   строка 2: high = 2412.25 < close = 2412.50 (плохой high)
    #   строка 3: volume = 0
    #   строка 4: метка с -05:00 вместо +00:00
    rows = [
        ["2017-06-01 00:00:00+00:00", 2412.25, 2412.50, 2412.00, 2412.25, 295],
        ["2017-06-01 00:01:00+00:00", 2412.10, 2412.50, 2412.00, 2412.25, 283],
        ["2017-06-01 00:02:00+00:00", 2412.25, 2412.25, 2412.00, 2412.50, 163],
        ["2017-06-01 00:03:00+00:00", 2412.50, 2412.75, 2412.00, 2412.25, 0],
        ["2017-05-31 19:04:00-05:00", 2412.50, 2412.50, 2412.50, 2412.50, 56],
    ]
    df = pd.DataFrame(rows, columns=["ts_event", "open", "high", "low", "close", "volume"])
    df["rtype"] = 33
    df["publisher_id"] = 1
    df["instrument_id"] = 9006
    df["symbol"] = "ES.n.0"
    return df


def test_check_format_finds_planted_errors():
    r = check_format(make_sample())
    assert r["n_rows"] == 5
    assert r["rtype_values"] == [33]
    assert r["symbol_values"] == ["ES.n.0"]
    assert r["n_instruments"] == 1
    assert r["bad_tz_suffix"] == 1
    assert r["n_nan"] == {}
    assert r["off_tick"] == {"open": 1, "high": 0, "low": 0, "close": 0}
    assert r["bad_high"] == 1
    assert r["bad_low"] == 0
    assert r["bad_volume"] == 1


def test_check_format_clean_data_has_no_errors():
    df = make_sample().iloc[[0]]  # только первая, правильная строка
    r = check_format(df)
    assert r["bad_tz_suffix"] == 0
    assert r["off_tick"] == {"open": 0, "high": 0, "low": 0, "close": 0}
    assert r["bad_high"] == 0
    assert r["bad_low"] == 0
    assert r["bad_volume"] == 0


def test_nan_is_counted_separately():
    df = make_sample().iloc[[0, 2]].copy()
    df.loc[df.index[0], "high"] = float("nan")
    r = check_format(df)
    assert r["n_nan"] == {"high": 1}
    # NaN не попадает в bad_high: сравнение с NaN даёт False
    assert r["bad_high"] == 1  # только заложенная строка 2


def utc(*texts):
    return pd.Series(pd.to_datetime(list(texts), utc=True))


def test_minute_profile_median():
    # 5 баров: три в 00:00 (объёмы 10, 20, 1000), два в 00:01 (5, 7)
    ts_event = utc("2023-01-02 00:00", "2023-01-03 00:00", "2023-01-04 00:00",
             "2023-01-02 00:01", "2023-01-03 00:01")
    vol = pd.Series([10, 20, 1000, 5, 7])
    p = minute_profile(ts_event, vol, "UTC")
    assert p["00:00"] == 20   # медиана, выброс 1000 не влияет
    assert p["00:01"] == 6


def test_minute_profile_dst():
    # Летом NY = UTC-4, зимой NY = UTC-5. Оба бара в NY должны стать 09:30.
    ts_event = utc("2023-07-14 13:30", "2023-01-13 14:30")
    vol = pd.Series([100, 200])
    p = minute_profile(ts_event, vol, "America/New_York")
    assert list(p.index) == ["09:30"]
    assert p["09:30"] == 150


def test_session_starts_around_us_dst():
    # Переход США на летнее время: воскресенье 2023-03-12.
    ts_event = utc(
        "2023-03-09 21:58", "2023-03-09 21:59",   # чт, закрытие 16:59 EST
        "2023-03-09 23:00", "2023-03-09 23:01",   # чт, открытие 18:00 EST
        "2023-03-12 22:00", "2023-03-12 22:01",   # вс, открытие 18:00 EDT
    )
    # Внутри сессии нет длинных разрывов, иначе они тоже станут "открытиями".
    starts, n_neg = session_starts(ts_event)
    assert n_neg == 0
    assert list(starts["utc_time"]) == ["23:00", "22:00"]
    assert list(starts["ny_time"]) == ["18:00", "18:00"]
    changes = start_time_changes(starts)
    assert list(changes["utc_time"]) == ["22:00"]
    assert changes["ts_utc"].iloc[0] == pd.Timestamp("2023-03-12 22:00", tz="UTC")


def test_session_starts_gap_boundary():
    # Разрыв 44 мин — не открытие, 45 мин — открытие (условие >=).
    ts_event = utc("2023-01-02 10:00", "2023-01-02 10:44", "2023-01-02 11:29")
    starts, n_neg = session_starts(ts_event, min_gap_minutes=45)
    assert list(starts["utc_time"]) == ["11:29"]


def test_session_starts_counts_negative_gap():
    ts_event = utc("2023-01-02 10:00", "2023-01-02 09:00", "2023-01-02 10:01")
    starts, n_neg = session_starts(ts_event)
    assert n_neg == 1


def test_count_bars_at_ny_minutes_summer_and_winter():
    # 18:00 NY летом = 22:00 UTC, зимой = 23:00 UTC
    ts_event = utc("2023-07-10 22:00",   # 18:00 NY (лето)
             "2023-01-09 23:00",   # 18:00 NY (зима)
             "2023-07-10 20:59",   # 16:59 NY
             "2023-07-10 21:00",   # 17:00 NY
             "2023-01-09 22:00")   # 17:00 NY (зима)
    c = count_bars_at_ny_minutes(ts_event, ["16:59", "17:00", "18:00", "18:01"])
    assert c["16:59"] == 1
    assert c["17:00"] == 2
    assert c["18:00"] == 2
    assert c["18:01"] == 0


def test_bars_between_ny_inclusive_and_dst_day():
    # 2023-03-13 (понедельник после перехода): 9:30 NY = 13:30 UTC
    ts_event = utc("2023-03-13 13:28", "2023-03-13 13:29", "2023-03-13 13:30",
             "2023-03-13 13:31", "2023-03-13 13:32")
    df = pd.DataFrame({"open": [1.0, 2, 3, 4, 5], "high": 0.0, "low": 0.0,
                       "close": 0.0, "volume": 1, "instrument_id": 1})
    out = bars_between_ny(df, ts_event, "2023-03-13 09:29", "2023-03-13 09:31")
    assert list(out["ny_time"]) == ["2023-03-13 09:29", "2023-03-13 09:30",
                                    "2023-03-13 09:31"]
    assert list(out["open"]) == [2.0, 3.0, 4.0]   # концы включены


def test_recon_trade_date_boundaries():
    ts_event = utc("2023-01-08 23:00",   # вс 18:00 EST -> понедельник 09.01
             "2023-01-12 22:59",   # чт 17:59 EST -> четверг 12.01
             "2023-01-12 23:00",   # чт 18:00 EST -> пятница 13.01
             "2023-03-12 22:00",   # вс 18:00 EDT (день перехода) -> пн 13.03
             "2023-03-13 13:30")   # пн 09:30 EDT -> пн 13.03
    td = recon_trade_date(ts_event)
    got = [d.strftime("%Y-%m-%d") for d in td]
    assert got == ["2023-01-09", "2023-01-12", "2023-01-13", "2023-03-13", "2023-03-13"]


def test_bars_per_day_rth_edges():
    # Зима (NY = UTC-5). Границы RTH для меток по началу минуты.
    ts_event = utc("2023-01-10 14:29",   # 09:29 — не RTH
             "2023-01-10 14:30",   # 09:30 — RTH
             "2023-01-10 20:59",   # 15:59 — RTH
             "2023-01-10 21:00",   # 16:00 — не RTH
             "2023-01-10 23:00")   # 18:00 — уже следующий торговый день
    out = bars_per_day(ts_event)
    day1 = out.loc[pd.Timestamp("2023-01-10")]
    day2 = out.loc[pd.Timestamp("2023-01-11")]
    assert (day1["n_total"], day1["n_rth"], day1["n_eth"]) == (4, 2, 2)
    assert (day2["n_total"], day2["n_rth"], day2["n_eth"]) == (1, 0, 1)


def test_gaps_report_kinds():
    ts_event = utc("2023-01-10 21:59",   # вт 16:59 EST
             "2023-01-10 23:00",   # вт 18:00 — обычная пауза
             "2023-01-11 03:00",   # ср 22:00 — дыра 4 часа
             "2023-01-11 03:01",
             "2023-01-13 21:59",   # пт 16:59 (разрыв ~2 дня -> other)
             "2023-01-15 23:00")   # вс 18:00 — выходные
    r = gaps_report(ts_event)
    assert list(r["kind"]) == ["pause", "other", "other", "weekend"]
    assert r["gap_minutes"].iloc[0] == 61
    assert str(r["next_ny"].iloc[0].tz) == "America/New_York"


def test_duplicates_count():
    ts_event = utc("2023-01-10 10:00", "2023-01-10 10:01", "2023-01-10 10:01",
             "2023-01-10 10:02", "2023-01-10 10:03")
    assert duplicates_count(ts_event) == 1


def make_bars(times, ids, opens, closes):
    df = pd.DataFrame({"instrument_id": ids, "open": opens, "close": closes})
    return df, utc(*times)


def test_roll_points_single_roll():
    # Зима: 16:59 EST = 21:59 UTC, 18:00 EST = 23:00 UTC. Ролл на открытии 18:00.
    df, ts_event = make_bars(
        ["2023-03-08 21:58", "2023-03-08 21:59", "2023-03-08 23:00",
         "2023-03-08 23:01", "2023-03-08 23:02", "2023-03-08 23:03"],
        ids=[1, 1, 2, 2, 2, 2],
        opens=[4000.0, 4000.25, 4040.0, 4040.5, 4041.0, 4041.25],
        closes=[4000.25, 4000.5, 4040.5, 4041.0, 4041.25, 4041.0])
    r = roll_points(df, ts_event)
    assert len(r) == 1
    assert (r["old_id"].iloc[0], r["new_id"].iloc[0]) == (1, 2)
    assert r["close_old"].iloc[0] == 4000.5
    assert r["open_new"].iloc[0] == 4040.0
    assert r["jump"].iloc[0] == 39.5
    assert r["next_ny"].iloc[0].strftime("%H:%M") == "18:00"


def test_roll_points_flip_flop():
    df, ts_event = make_bars(
        ["2023-03-08 10:00", "2023-03-08 10:01", "2023-03-08 10:02",
         "2023-03-08 10:03", "2023-03-08 10:04"],
        ids=[1, 2, 1, 1, 2], opens=[1.0] * 5, closes=[1.0] * 5)
    r = roll_points(df, ts_event)
    assert list(zip(r["old_id"], r["new_id"])) == [(1, 2), (2, 1), (1, 2)]


def test_jumps_at_utc_time_excludes_roll_and_gaps():
    df, ts_event = make_bars(
        ["2023-01-09 23:59", "2023-01-10 00:00",     # 00:00 без смены: скачок +0.25
         "2023-01-10 23:59", "2023-01-11 00:00",     # 00:00 со сменой контракта
         "2023-01-11 23:50", "2023-01-12 00:00"],    # 00:00, но предыдущий бар 10 мин назад
        ids=[1, 1, 1, 2, 2, 2],
        opens=[100.0, 100.75, 101.0, 140.0, 140.0, 141.0],
        closes=[100.5, 101.0, 101.25, 140.25, 140.5, 141.0])
    j = jumps_at_utc_time(df, ts_event, "00:00")
    assert list(j) == [0.25]   # 100.75 - 100.5; ролл и разрыв не попали


def test_third_friday_known_expirations():
    assert third_friday(2023, 3) == pd.Timestamp("2023-03-17")
    assert third_friday(2024, 6) == pd.Timestamp("2024-06-21")
    assert third_friday(2025, 12) == pd.Timestamp("2025-12-19")
    assert third_friday(2021, 10) == pd.Timestamp("2021-10-15")   # 1-е число — пятница


def test_roll_flags_window_and_edges():
    days = pd.DatetimeIndex(["2024-03-07", "2024-03-08", "2024-03-11", "2024-03-12",
                             "2024-03-13", "2024-03-14", "2024-03-15"])
    f = roll_flags(days, [pd.Timestamp("2024-03-13")], window=3)
    assert list(f["roll_day"]) == [False, False, False, False, True, False, False]
    # 3 торговых дня ДО ролла: пт 08, пн 11, вт 12 (выходные не считаются)
    assert list(f["roll_window"]) == [False, True, True, True, False, False, False]


def test_roll_flags_window_clipped_at_start():
    days = pd.DatetimeIndex(["2024-03-12", "2024-03-13", "2024-03-14"])
    f = roll_flags(days, [pd.Timestamp("2024-03-13")], window=3)
    assert list(f["roll_window"]) == [True, False, False]


def test_read_raw_csv_keeps_time_as_text(tmp_path):
    path = tmp_path / "mini.csv"
    path.write_text(
        "ts_event,rtype,publisher_id,instrument_id,open,high,low,close,volume,symbol\n"
        "2017-06-01 00:00:00+00:00,33,1,9006,2412.25,2412.25,2412.0,2412.25,295,ES.n.0\n"
        "2017-06-01 00:01:00+00:00,33,1,9006,2412.0,2412.5,2412.0,2412.25,283,ES.n.0\n"
        "2017-06-01 00:02:00+00:00,33,1,9006,2412.25,2412.5,2412.25,2412.5,163,ES.n.0\n")
    df = read_raw_csv(path)
    assert len(df) == 3
    assert df["ts_event"].iloc[0] == "2017-06-01 00:00:00+00:00"   # текст, не разобран
    assert read_raw_csv(path, nrows=2).shape[0] == 2


def test_parse_ts_event_utc_and_ny():
    df = pd.DataFrame({"ts_event": ["2023-07-14 13:30:00+00:00", "2023-01-13 14:30:00+00:00"]})
    ts_event = parse_ts_event(df)
    assert str(ts_event.dt.tz) == "UTC"
    ny = ts_event.dt.tz_convert("America/New_York").dt.strftime("%H:%M")
    assert list(ny) == ["09:30", "09:30"]   # лето UTC-4, зима UTC-5


def test_parse_ts_event_rejects_unexpected_format():
    # Другой формат времени должен ВЫЗВАТЬ ОШИБКУ, а не быть молча угадан
    df = pd.DataFrame({"ts_event": ["2023-07-14T13:30Z"]})
    try:
        parse_ts_event(df)
        raised = False
    except ValueError:
        raised = True
    assert raised


# ----- Часть Б: to_bars -----
from data import to_bars, BAR_COLS
import pytest


def make_raw(texts):
    """Сырые строки с заданными ts_event и простыми ценами 100, 101, ..."""
    n = len(texts)
    return pd.DataFrame({
        "ts_event": texts,
        "rtype": 33, "publisher_id": 1, "instrument_id": 736,
        "open": [100.0 + i for i in range(n)],
        "high": [100.5 + i for i in range(n)],
        "low": [99.5 + i for i in range(n)],
        "close": [100.25 + i for i in range(n)],
        "volume": [10 * (i + 1) for i in range(n)],
        "symbol": "ES.n.0",
    })


def ny(text):
    return pd.Timestamp(text, tz="America/New_York")


def test_to_bars_open_of_rth_summer_and_winter():
    # Первый бар RTH: ts_event 9:30 NY (13:30 UTC летом, 14:30 зимой) -> ts 9:31 NY
    bars = to_bars(make_raw(["2019-01-15 14:30:00+00:00", "2019-05-15 13:30:00+00:00"]))
    assert bars["ts"].tolist() == [ny("2019-01-15 09:31"), ny("2019-05-15 09:31")]


def test_to_bars_columns_values_and_skipped_minute():
    # Минуты 13:31–13:34 без сделок: конец первого бара = 9:31, а НЕ 9:35
    raw = make_raw(["2019-05-15 13:30:00+00:00", "2019-05-15 13:35:00+00:00"])
    bars = to_bars(raw)
    assert list(bars.columns) == BAR_COLS
    assert len(bars) == 2                          # ничего не дописано
    assert bars["ts"].tolist() == [ny("2019-05-15 09:31"), ny("2019-05-15 09:36")]
    assert bars["open"].tolist() == [100.0, 101.0]
    assert bars["volume"].tolist() == [10, 20]
    assert str(bars["ts"].dt.tz) == "America/New_York"


def test_to_bars_november_hour_repeats():
    # 2019-11-03: часы NY 01:30 бывают дважды — сначала летнее (-04), потом зимнее (-05)
    bars = to_bars(make_raw(["2019-11-03 05:29:00+00:00", "2019-11-03 06:29:00+00:00"]))
    clock = bars["ts"].dt.strftime("%H:%M %z").tolist()
    assert clock == ["01:30 -0400", "01:30 -0500"]
    assert bars["ts"].iloc[1] - bars["ts"].iloc[0] == pd.Timedelta(hours=1)


def test_to_bars_march_hour_skipped():
    # 2019-03-10: после 01:59 NY сразу 03:00 (02:xx не существует)
    bars = to_bars(make_raw(["2019-03-10 06:58:00+00:00", "2019-03-10 06:59:00+00:00"]))
    assert bars["ts"].dt.strftime("%H:%M").tolist() == ["01:59", "03:00"]


def test_to_bars_rejects_bad_input():
    with pytest.raises(ValueError, match="не в UTC"):
        to_bars(make_raw(["2019-05-15 09:30:00-04:00"]))
    with pytest.raises(ValueError, match="не возрастает"):
        to_bars(make_raw(["2019-05-15 13:31:00+00:00", "2019-05-15 13:30:00+00:00"]))
    with pytest.raises(ValueError, match="дубли"):
        to_bars(make_raw(["2019-05-15 13:30:00+00:00", "2019-05-15 13:30:00+00:00"]))


# ----- Часть Б: save_bars / load_bars -----
from data import save_bars, load_bars


def test_save_load_roundtrip_keeps_values_and_tz(tmp_path):
    # Ноябрьский повтор 01:30 — самый хрупкий случай для зоны
    bars = to_bars(make_raw(["2019-11-03 05:29:00+00:00", "2019-11-03 06:29:00+00:00",
                             "2019-11-03 13:30:00+00:00"]))
    path = tmp_path / "sub" / "bars.parquet"        # папки sub ещё нет
    save_bars(bars, path)
    back = load_bars(path)
    pd.testing.assert_frame_equal(back, bars)       # значения, типы, зона — всё совпадает
    assert back["ts"].dt.strftime("%H:%M %z").tolist() == ["01:30 -0400", "01:30 -0500", "08:31 -0500"]


def test_save_bars_rejects_wrong_columns(tmp_path):
    bars = to_bars(make_raw(["2019-05-15 13:30:00+00:00"]))
    with pytest.raises(ValueError, match="колонки"):
        save_bars(bars.drop(columns="volume"), tmp_path / "x.parquet")


def test_load_bars_rejects_wrong_columns_and_lost_tz(tmp_path):
    bars = to_bars(make_raw(["2019-05-15 13:30:00+00:00"]))
    bars.drop(columns="volume").to_parquet(tmp_path / "a.parquet", index=False)
    with pytest.raises(ValueError, match="колонки"):
        load_bars(tmp_path / "a.parquet")
    utc_bars = bars.copy()
    utc_bars["ts"] = utc_bars["ts"].dt.tz_convert("UTC")      # зона «потерялась»
    utc_bars.to_parquet(tmp_path / "b.parquet", index=False)
    with pytest.raises(ValueError, match="зона"):
        load_bars(tmp_path / "b.parquet")
