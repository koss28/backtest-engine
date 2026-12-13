"""Общие индикаторы. Все считаются ТОЛЬКО по прошлым и текущему значению (без center, без bfill).

Значение в строке t использует строки <= t: известно в момент закрытия бара t.
Первые значения до прогрева — NaN (а не «примерно посчитанные»).
"""
import numpy as np
import pandas as pd


def sma(x, n):
    """Простое среднее за n строк, включая текущую."""
    return x.rolling(n).mean()


def ema(x, n):
    """Экспонента с alpha = 2/(n+1); старт — SMA первых n значений (как в TradingView)."""
    return _recursive_mean(x, n, alpha=2.0 / (n + 1))


def wilder(x, n):
    """Сглаживание Уайлдера: alpha = 1/n; старт — SMA первых n значений."""
    return _recursive_mean(x, n, alpha=1.0 / n)


def _recursive_mean(x, n, alpha):
    """avg[t] = avg[t−1] + alpha × (x[t] − avg[t−1]); первое значение — среднее первых n не-NaN."""
    values = x.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    valid = np.flatnonzero(~np.isnan(values))
    if len(valid) < n:
        return pd.Series(out, index=x.index)
    first = valid[n - 1]                         # строка, где набралось n значений
    out[first] = values[valid[:n]].mean()
    for t in range(first + 1, len(values)):
        out[t] = out[t - 1] + alpha * (values[t] - out[t - 1])
    return pd.Series(out, index=x.index)


def rsi(close, n):
    """RSI Уайлдера. Отличие от «SMA-версии»: средние прирост/убыток сглаживаются 1/n, а не окном n."""
    change = close.diff()
    gain = wilder(change.clip(lower=0), n)
    loss = wilder((-change).clip(lower=0), n)
    # loss == 0 -> RSI = 100 (одни приросты); gain == loss == 0 -> 50
    rs = gain / loss
    out = 100 - 100 / (1 + rs)
    out[(loss == 0) & (gain > 0)] = 100.0
    out[(loss == 0) & (gain == 0)] = 50.0
    return out


def true_range(high, low, close):
    """TR = max(high − low, |high − close вчера|, |low − close вчера|); в первой строке — high − low."""
    prev = close.shift(1)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return tr


def atr(high, low, close, n):
    """ATR Уайлдера."""
    return wilder(true_range(high, low, close), n)


def adx(high, low, close, n):
    """ADX Уайлдера: +DM/−DM и TR сглаживаются 1/n, DX = |+DI − −DI| / (+DI + −DI) × 100, ADX = Уайлдер(DX)."""
    up = high.diff()
    down = -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    plus_dm[up.isna()] = np.nan                  # в первой строке движения ещё нет
    minus_dm[up.isna()] = np.nan
    tr = true_range(high, low, close)
    tr[up.isna()] = np.nan
    atr_n = wilder(tr, n)
    plus_di = 100 * wilder(plus_dm, n) / atr_n
    minus_di = 100 * wilder(minus_dm, n) / atr_n
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    return wilder(dx, n)


def ibs(high, low, close):
    """Internal Bar Strength = (close − low) / (high − low); при high == low -> 0.5."""
    rng = high - low
    out = (close - low) / rng.where(rng != 0)
    return out.fillna(0.5).where(close.notna())
