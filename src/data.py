"""Модуль 1: загрузка и проверка сырых данных ES.

Часть А (разведка): только читаем и считаем, ничего не исправляем.

Имена времени (РИСК: метки баров):
  ts_event — НАЧАЛО минуты (как в сырых данных). Фильтры: >= начало, < конец.
  ts       — КОНЕЦ минуты = ts_event + 1 мин (целевой формат). Фильтры: > начало, <= конец.
Часть А (разведка) работает с ts_event; часть Б (to_bars и далее) — с ts.
"""
from pathlib import Path

import pandas as pd

PRICE_COLS = ["open", "high", "low", "close"]


def read_raw_csv(path, nrows=None):
    """Читает сырой CSV как есть. Время оставляем строкой."""
    # РИСК: таймзоны. Если разобрать ts_event сразу с utc=True,
    # pandas молча переведёт любые смещения в UTC, и мы не узнаем,
    # были ли в файле разные зоны. Поэтому сначала читаем строкой.
    df = pd.read_csv(path, nrows=nrows, dtype={"ts_event": str})
    return df


def check_format(df):
    """Считает нарушения формата. Возвращает словарь, ничего не меняет."""
    result = {}
    result["n_rows"] = len(df)

    # Какие значения встречаются в служебных колонках (ожидаем по одному)
    result["rtype_values"] = sorted(df["rtype"].unique().tolist())
    result["publisher_values"] = sorted(df["publisher_id"].unique().tolist())
    result["symbol_values"] = sorted(df["symbol"].unique().tolist())
    result["n_instruments"] = df["instrument_id"].nunique()

    # РИСК: таймзоны. Проверяем суффикс на строке, до разбора времени.
    ends_utc = df["ts_event"].str.endswith("+00:00")
    result["bad_tz_suffix"] = int((~ends_utc).sum())

    # Пропуски по каждой колонке (только те, где они есть)
    nan_counts = df.isna().sum()
    result["n_nan"] = nan_counts[nan_counts > 0].to_dict()

    # Кратность тику 0.25: цена * 4 должна быть целым числом
    off_tick = {}
    for col in PRICE_COLS:
        times4 = df[col] * 4
        # NaN != NaN даёт True, поэтому пропуски исключаем явно
        is_off = (times4 != times4.round()) & times4.notna()
        off_tick[col] = int(is_off.sum())
    result["off_tick"] = off_tick

    # Логика OHLC: high — максимум бара, low — минимум бара
    body_max = df[["open", "close"]].max(axis=1)
    body_min = df[["open", "close"]].min(axis=1)
    bad_high = (df["high"] < body_max) | (df["high"] < df["low"])
    bad_low = df["low"] > body_min
    result["bad_high"] = int(bad_high.sum())
    result["bad_low"] = int(bad_low.sum())

    # Объём должен быть положительным
    result["bad_volume"] = int((df["volume"] <= 0).sum())
    return result


def parse_ts_event(df):
    """Текст ts_event -> время UTC (tz-aware).

    Вызывать только если check_format показал bad_tz_suffix == 0.
    """
    ts_event = pd.to_datetime(df["ts_event"], format="%Y-%m-%d %H:%M:%S%z", utc=True)
    return ts_event


def minute_profile(ts_event, volume, tz):
    """Медиана объёма для каждой минуты суток в зоне tz."""
    # РИСК: таймзоны. tz_convert ПЕРЕВОДИТ время (13:30 UTC -> 9:30 NY летом).
    # tz_localize только приписал бы зону без сдвига — молчаливая ошибка.
    local = ts_event.dt.tz_convert(tz)
    minute_of_day = local.dt.hour * 60 + local.dt.minute
    profile = volume.groupby(minute_of_day.values).median()
    labels = []
    for m in profile.index:
        labels.append(f"{m // 60:02d}:{m % 60:02d}")
    profile.index = labels
    return profile


def session_starts(ts_event, min_gap_minutes=45):
    """Бары, перед которыми был разрыв >= min_gap_minutes.

    Возвращает (таблица открытий, число отрицательных разрывов).
    """
    # РИСК: diff берёт ПРЕДЫДУЩУЮ строку. Если данные не отсортированы,
    # разрыв может быть отрицательным. Не сортируем, а считаем такие случаи.
    gap = ts_event.diff()
    n_negative = int((gap < pd.Timedelta(0)).sum())
    is_start = gap >= pd.Timedelta(minutes=min_gap_minutes)
    start_ts = ts_event[is_start]
    starts = pd.DataFrame({
        "ts_utc": start_ts,
        "utc_time": start_ts.dt.strftime("%H:%M"),
        "ny_time": start_ts.dt.tz_convert("America/New_York").dt.strftime("%H:%M"),
        "gap_minutes": gap[is_start].dt.total_seconds() / 60,
    })
    return starts, n_negative


def count_bars_at_ny_minutes(ts_event, minutes):
    """Сколько баров приходится на каждую минуту NY из списка ("HH:MM")."""
    # РИСК: таймзоны. Только tz_convert, никаких ручных сдвигов на -4/-5 ч.
    ny_text = ts_event.dt.tz_convert("America/New_York").dt.strftime("%H:%M")
    counts = {}
    for m in minutes:
        counts[m] = int((ny_text == m).sum())
    return pd.Series(counts)


def bars_between_ny(df, ts_event, start, end):
    """Бары между start и end по времени NY (оба конца включены).

    start, end — текст вида "2019-05-15 09:28".
    """
    ny = ts_event.dt.tz_convert("America/New_York")
    t0 = pd.Timestamp(start, tz="America/New_York")
    t1 = pd.Timestamp(end, tz="America/New_York")
    mask = (ny >= t0) & (ny <= t1)
    out = df.loc[mask, ["open", "high", "low", "close", "volume", "instrument_id"]].copy()
    out.insert(0, "ny_time", ny[mask].dt.strftime("%Y-%m-%d %H:%M"))
    return out


def start_time_changes(starts):
    """Строки, где время открытия по UTC отличается от предыдущего открытия."""
    prev_time = starts["utc_time"].shift(1)
    changed = (starts["utc_time"] != prev_time) & prev_time.notna()
    return starts[changed]


NY = "America/New_York"


def recon_trade_date(ts_event):
    """Черновой торговый день CME: бар, начавшийся в 18:00 NY и позже,
    относится к следующему календарному дню. Только для разведки."""
    ny = ts_event.dt.tz_convert(NY)
    day = ny.dt.tz_localize(None).dt.normalize()   # полночь календарного дня NY
    minute_of_day = ny.dt.hour * 60 + ny.dt.minute
    # РИСК: метки баров. ts_event = НАЧАЛО минуты, поэтому ">= 18:00".
    # Для ts (конец минуты) в sessions.py будет "> 18:00".
    after_open = minute_of_day >= 18 * 60
    trade_date = day + pd.to_timedelta(after_open.astype(int), unit="D")
    return trade_date


def bars_per_day(ts_event):
    """Число баров по торговым дням: всего, RTH, ETH, первый и последний бар (NY)."""
    ny = ts_event.dt.tz_convert(NY)
    minute_of_day = ny.dt.hour * 60 + ny.dt.minute
    # РИСК: метки баров. Фильтр RTH для меток по НАЧАЛУ минуты.
    is_rth = (minute_of_day >= 9 * 60 + 30) & (minute_of_day < 16 * 60)
    frame = pd.DataFrame({"trade_date": recon_trade_date(ts_event), "is_rth": is_rth, "ny": ny})
    groups = frame.groupby("trade_date")
    out = pd.DataFrame({
        "n_total": groups.size(),
        "n_rth": groups["is_rth"].sum(),
        "first_ny": groups["ny"].min(),
        "last_ny": groups["ny"].max(),
    })
    out["n_eth"] = out["n_total"] - out["n_rth"]
    return out


def gaps_report(ts_event, min_minutes=30):
    """Разрывы между соседними барами >= min_minutes с ярлыком pause/weekend/other."""
    gap = ts_event.diff()
    mask = gap >= pd.Timedelta(minutes=min_minutes)
    prev_ny = ts_event.shift(1)[mask].dt.tz_convert(NY)
    next_ny = ts_event[mask].dt.tz_convert(NY)
    kinds = []
    for p, n in zip(prev_ny, next_ny):
        p_hm = p.strftime("%H:%M")
        n_hm = n.strftime("%H:%M")
        if p_hm == "16:59" and n_hm == "18:00" and p.date() == n.date():
            kinds.append("pause")
        elif p.weekday() == 4 and n.weekday() == 6 and p_hm == "16:59" and n_hm == "18:00":
            kinds.append("weekend")   # пятница 16:59 -> воскресенье 18:00
        else:
            kinds.append("other")
    # .values отбросил бы таймзону (вернул бы UTC без пометки),
    # поэтому выравниваем индекс через reset_index.
    report = pd.DataFrame({
        "prev_ny": prev_ny.reset_index(drop=True),
        "next_ny": next_ny.reset_index(drop=True),
        "gap_minutes": (gap[mask].dt.total_seconds() / 60).reset_index(drop=True),
        "kind": kinds,
    })
    return report


def duplicates_count(ts_event):
    """Сколько меток времени повторяются (вторая и следующие копии)."""
    return int(ts_event.duplicated().sum())


def roll_points(df, ts_event):
    """Смены instrument_id: одна строка на каждую смену контракта."""
    ids = df["instrument_id"]
    prev_id = ids.shift(1)
    changed = (ids != prev_id) & prev_id.notna()
    out = pd.DataFrame({
        "prev_ny": ts_event.shift(1)[changed].dt.tz_convert(NY),
        "next_ny": ts_event[changed].dt.tz_convert(NY),
        "old_id": prev_id[changed].astype(int),
        "new_id": ids[changed],
        "close_old": df["close"].shift(1)[changed],
        "open_new": df["open"][changed],
    }).reset_index(drop=True)
    # РИСК: роллы. Скачок = разница цен двух контрактов + обычное движение
    # за паузу. Доходность через ролл — фиктивная, сделки через ролл не держим.
    out["jump"] = out["open_new"] - out["close_old"]
    return out


def jumps_at_utc_time(df, ts_event, hhmm):
    """Скачки open - предыдущий close в баре hhmm (UTC) БЕЗ смены контракта,
    когда предыдущий бар ровно на минуту раньше. База для сравнения с роллами
    (роллы в этом источнике происходят в 00:00 UTC)."""
    one_min = ts_event.diff() == pd.Timedelta(minutes=1)
    same_id = df["instrument_id"] == df["instrument_id"].shift(1)
    at_time = ts_event.dt.strftime("%H:%M") == hhmm
    is_base = one_min & same_id & at_time
    jump = df["open"] - df["close"].shift(1)
    return jump[is_base]


def third_friday(year, month):
    """Третья пятница месяца (экспирация квартальных ES)."""
    first = pd.Timestamp(year=year, month=month, day=1)
    days_to_friday = (4 - first.weekday()) % 7   # пн=0 ... пт=4
    return first + pd.Timedelta(days=days_to_friday + 14)


def roll_flags(trade_days, roll_days, window=3):
    """Флаги по торговым дням: roll_day (день смены контракта) и
    roll_window (window торговых дней ДО смены: уходящий контракт, объём падает).

    trade_days — отсортированный список торговых дней (DatetimeIndex),
    roll_days  — торговые дни, в которые сменился instrument_id.
    """
    # РИСК: отбор дней по будущей информации. Здесь дата ролла берётся из данных,
    # но она предсказуема по календарю (вт 00:00 UTC за 2 дня до экспирации),
    # то есть известна заранее. Если правило источника изменится — проверить.
    flags = pd.DataFrame({"roll_day": False, "roll_window": False}, index=trade_days)
    for d in roll_days:
        i = trade_days.get_loc(d)
        flags.iloc[i, 0] = True                        # roll_day
        start = max(i - window, 0)
        flags.iloc[start:i, 1] = True                  # roll_window: [i-window, i)
    return flags


# ---------------------------------------------------------------------------
# Часть Б: перевод в целевой формат. Здесь время — ts (КОНЕЦ минуты, NY).
# ---------------------------------------------------------------------------
BAR_COLS = ["ts", "open", "high", "low", "close", "volume", "instrument_id"]


def to_bars(raw):
    """Сырые строки -> бары целевого формата.

    ts = ts_event + 1 минута (КОНЕЦ бара), таймзона America/New_York.
    Ничего не удаляет и не заполняет: строк на выходе столько же, сколько на входе.
    """
    # РИСК: таймзоны. parse_ts_event молча переведёт любое смещение в UTC,
    # поэтому сначала требуем, чтобы ВСЕ метки были с +00:00.
    if not raw["ts_event"].str.endswith("+00:00").all():
        raise ValueError("ts_event: есть метки не в UTC (+00:00)")
    ts_event = parse_ts_event(raw)                    # НАЧАЛО минуты, UTC

    # РИСК: метки баров. Конец бара = его же начало + 1 мин,
    # а НЕ метка следующей строки (минуты без сделок в файле пропущены).
    ts_utc = ts_event + pd.Timedelta(minutes=1)
    # РИСК: таймзоны. tz_convert меняет часы на циферблате, момент тот же.
    # tz_localize здесь был бы ошибкой: время сдвинулось бы на 4–5 часов.
    ts = ts_utc.dt.tz_convert(NY)

    bars = raw[["open", "high", "low", "close", "volume", "instrument_id"]].copy()
    bars.insert(0, "ts", ts)
    bars = bars.reset_index(drop=True)

    # РИСК: летнее время. Сравниваем моменты времени, а не часы на циферблате:
    # в ноябре 01:30 NY бывает дважды (-04:00 и -05:00), это разные моменты.
    if not bars["ts"].is_monotonic_increasing:
        raise ValueError("ts не возрастает: порядок строк нарушен")
    if bars["ts"].duplicated().any():
        raise ValueError("ts: есть дубли")
    return bars


def save_bars(bars, path):
    """Сохраняет бары целевого формата в Parquet. Папка создаётся, если её нет."""
    if list(bars.columns) != BAR_COLS:
        raise ValueError(f"колонки {list(bars.columns)}, ожидались {BAR_COLS}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # index=False: номер строки не сохраняем, вся информация — в колонках
    bars.to_parquet(path, index=False)


def load_bars(path):
    """Читает бары из Parquet и проверяет, что формат не испортился по дороге."""
    bars = pd.read_parquet(path)
    if list(bars.columns) != BAR_COLS:
        raise ValueError(f"колонки {list(bars.columns)}, ожидались {BAR_COLS}")
    # РИСК: таймзоны. Parquet хранит момент в UTC + имя зоны отдельно.
    # Если имя зоны потерялось, время вернётся «голым» или в UTC — останавливаемся.
    if str(bars["ts"].dt.tz) != NY:
        raise ValueError(f"ts: зона {bars['ts'].dt.tz}, ожидалась {NY}")
    return bars
