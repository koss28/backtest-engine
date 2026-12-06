"""Модуль 2: разметка сессий по барам целевого формата.

Вход: бары из data.load_bars (ts = КОНЕЦ минуты, America/New_York).
РИСК: метки баров. Все фильтры здесь — под ts: "> начало" и "<= конец".
"""
import pandas as pd

import data

RTH_START = 9 * 60 + 30     # 9:30 NY в минутах от полуночи
RTH_END = 16 * 60           # 16:00 NY
DAY_START = 18 * 60         # 18:00 NY — начало торгового дня CME (Globex)


def minute_of_day(ts):
    """Минута суток по часам NY: 09:31 -> 571."""
    return ts.dt.hour * 60 + ts.dt.minute


def trade_date(ts):
    """Торговый день CME: бар, закончившийся ПОСЛЕ 18:00 NY, относится к следующему дню."""
    # РИСК: метки баров. Бар 17:59–18:00 (внутри паузы) имеет ts = 18:00 и относится
    # к ТЕКУЩЕМУ дню. Первый бар нового дня — ts = 18:01. Поэтому строго ">".
    # Воскресенье целиком — начало торгов понедельника: торгового дня "воскресенье" нет
    # (пример: бар паузы 2018-08-05, вс, ts 18:00).
    after_open = (minute_of_day(ts) > DAY_START) | (ts.dt.dayofweek == 6)
    # Календарная дата по часам NY. Зону убираем только ради даты: часы дальше не нужны.
    day = ts.dt.tz_localize(None).dt.normalize()
    return day + pd.to_timedelta(after_open.astype(int), unit="D")


def session(ts):
    """'RTH' для баров с ts 9:31–16:00 NY (конец минуты), иначе 'ETH'."""
    m = minute_of_day(ts)
    # РИСК: метки баров. Первый бар RTH — ts 9:31 (минута 9:30–9:31), последний — ts 16:00.
    is_rth = (m > RTH_START) & (m <= RTH_END)
    return is_rth.map({True: "RTH", False: "ETH"})


def roll_days(instrument_id, tdate):
    """Торговые дни, в которые сменился instrument_id (день первого бара нового контракта)."""
    prev = instrument_id.shift(1)
    changed = (instrument_id != prev) & prev.notna()
    # РИСК: роллы. Дата смены берётся из данных, но она предсказуема по календарю
    # (вт 00:00 UTC за 2 дня до экспирации), то есть известна заранее. Сменится правило — проверить.
    return pd.DatetimeIndex(tdate[changed].unique())


def add_sessions(bars):
    """Бары + trade_date, session, roll_day, roll_window. Строки и их порядок не меняются."""
    out = bars.copy()
    out["trade_date"] = trade_date(out["ts"])
    out["session"] = session(out["ts"])

    # Список торговых дней: ts растёт, значит и trade_date идёт по возрастанию
    days = pd.DatetimeIndex(out["trade_date"].unique())
    flags = data.roll_flags(days, roll_days(out["instrument_id"], out["trade_date"]))
    # РИСК: inner join / порядок строк. Не merge, а map: каждой строке — флаг её дня,
    # ни одна строка не выкидывается и не переставляется.
    out["roll_day"] = out["trade_date"].map(flags["roll_day"])
    out["roll_window"] = out["trade_date"].map(flags["roll_window"])
    return out


def load_sessions(path):
    """Бары из Parquet с разметкой сессий (считается на лету, ~1–2 с)."""
    return add_sessions(data.load_bars(path))
