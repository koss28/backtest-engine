"""Дневной VIX из CSV CBOE (data/raw/vix/VIX_History.csv, cdn.cboe.com, скачан 2026-12-13).

Формат: DATE (MM/DD/YYYY), OPEN, HIGH, LOW, CLOSE. До ~1992 OHLC совпадают (только закрытие).
РИСК: look-ahead. VIX считается до 16:15 ET: close/high/low дня t известны в 16:15, ПОСЛЕ конца RTH ES.
Решение «на закрытии ES» (15:59) может использовать VIX close только за вчера (t−1) и open за сегодня.
"""
import pandas as pd

VIX_COLS = ["open", "high", "low", "close"]


def load_vix(path):
    """VIX по датам (индекс — дата без времени). Ошибка, если формат не тот, есть дубли или нарушен порядок."""
    raw = pd.read_csv(path, dtype=str)
    if list(raw.columns) != ["DATE", "OPEN", "HIGH", "LOW", "CLOSE"]:
        raise ValueError(f"неожиданные колонки VIX: {list(raw.columns)}")
    # РИСК: формат даты. Явный формат: 01/02/1990 — 2 января, не 1 февраля.
    dates = pd.to_datetime(raw["DATE"], format="%m/%d/%Y")
    out = pd.DataFrame({c: raw[c.upper()].astype(float).to_numpy() for c in VIX_COLS}, index=dates)
    out.index.name = "date"
    if out.index.has_duplicates or not out.index.is_monotonic_increasing:
        raise ValueError("даты VIX повторяются или идут не по порядку")
    return out


def vix_on_days(vix, trade_dates):
    """VIX на торговые дни ES (trade_date). Дни, когда VIX не считался, — NaN (не заполняем молча).

    Колонки: open, high, low, close — за тот же день; prev_close — close VIX за предыдущий торговый день ES.
    """
    days = pd.DatetimeIndex(trade_dates)
    # РИСК: inner join. reindex по дням ES: строки ES не теряются, лишние дни VIX отбрасываются.
    out = vix[VIX_COLS].reindex(days)
    # «Вчера» = предыдущий торговый день ES (а не календарный): shift по дням ES
    out["prev_close"] = out["close"].shift(1)
    return out
