"""Минутки RTH -> N-минутные и дневные бары. Только основная сессия (RTH), время NY.

Вход: бары с разметкой (sessions.load_sessions), ts = КОНЕЦ минуты.
Выход: ts N-минутного бара — тоже КОНЕЦ окна (5м бар «10:05» = минуты с ts 10:01…10:05).
"""
import pandas as pd

from sessions import minute_of_day, RTH_START


def resample_rth(bars, minutes):
    """N-минутные бары RTH. Окна отсчитываются от 9:30 внутри каждого торгового дня.

    Колонки: trade_date, ts (конец окна), open, high, low, close, volume, n_bars, last_ts.
    """
    rth = bars[bars["session"] == "RTH"]
    m = minute_of_day(rth["ts"])
    # РИСК: метки баров. ts 9:31…9:35 -> окно 1 (конец 9:35); ts 9:36 -> окно 2. Поэтому (m − 9:30 − 1) // N.
    window = (m - RTH_START - 1) // minutes + 1
    g = rth.groupby([rth["trade_date"], window], sort=True)
    out = pd.DataFrame({
        "open": g["open"].first(),
        "high": g["high"].max(),
        "low": g["low"].min(),
        "close": g["close"].last(),
        "volume": g["volume"].sum(),
        "n_bars": g["open"].size(),
        # РИСК: минуты без сделок пропущены. Если минуты 10:05 нет, окно «10:05» закончилось
        # на последней реальной минуте — сигнал по этому окну ставим на неё (см. place_on_minutes).
        "last_ts": g["ts"].last(),
    })
    out.index.names = ["trade_date", "window"]
    out = out.reset_index()
    end_minute = RTH_START + out["window"] * minutes
    out["ts"] = (out["trade_date"] + pd.to_timedelta(end_minute, unit="min")).dt.tz_localize("America/New_York")
    return out.drop(columns="window")[["trade_date", "ts", "open", "high", "low", "close",
                                       "volume", "n_bars", "last_ts"]]


def place_on_minutes(bars, coarse, columns):
    """Перенести колонки N-минутных баров на минутные: значение ставится на минуту last_ts окна.

    Остальные минуты получают 0 для signal и NaN для прочих колонок. Индекс и порядок bars не меняются.
    """
    # РИСК: inner join. Не merge, а map по времени: строки bars не теряются и не размножаются.
    out = pd.DataFrame(index=bars.index)
    for col in columns:
        values = pd.Series(coarse[col].to_numpy(), index=coarse["last_ts"])
        out[col] = bars["ts"].map(values)
    if "signal" in out:
        out["signal"] = out["signal"].fillna(0).astype(int)
    return out


def daily_rth(bars):
    """Дневные бары RTH по торговым дням (индекс trade_date).

    open/high/low/close — весь RTH; для решений «на закрытии» (известно в 15:59):
      sig_close, sig_high, sig_low — по барам RTH БЕЗ последнего (последний бар ещё не закрыт);
      exec_close — open последнего бара RTH (заявка в 15:59:00).
    """
    rth = bars[bars["session"] == "RTH"]
    g = rth.groupby("trade_date", sort=True)
    # Бары без последнего бара дня: номер бара с конца дня >= 1
    from_end = g.cumcount(ascending=False)
    early = rth[from_end >= 1].groupby("trade_date")
    out = pd.DataFrame({
        "open": g["open"].first(),
        "high": g["high"].max(),
        "low": g["low"].min(),
        "close": g["close"].last(),
        "volume": g["volume"].sum(),
        "n_rth": g["open"].size(),
        "sig_close": early["close"].last(),
        "sig_high": early["high"].max(),
        "sig_low": early["low"].min(),
        "exec_close": g["open"].last(),
        "first_ts": g["ts"].first(),
        "last_ts": g["ts"].last(),
        "instrument_id": g["instrument_id"].last(),
        "roll_day": g["roll_day"].first(),
        "roll_window": g["roll_window"].first(),
    })
    return out
