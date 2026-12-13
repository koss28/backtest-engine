"""Тесты indicators.py и vwap.py: эталонные примеры, ручные расчёты, отсутствие заглядывания."""
import numpy as np
import pandas as pd
import pytest

from indicators import sma, ema, wilder, rsi, atr, adx, ibs, true_range
from vwap import session_vwap

# Эталон RSI(14) Уайлдера: пример StockCharts («RSI», ChartSchool, таблица xls).
# В тексте статьи цены округлены до центов (44.34 …) — по ним RSI на 0.07 ниже; эталон считали по точным.
WILDER_CLOSE = [44.3389, 44.0902, 44.1497, 43.6124, 44.3278, 44.8264, 45.0955, 45.4245, 45.8433, 46.0826,
                45.8931, 46.0328, 45.614, 46.282, 46.282, 46.0028, 46.0328, 46.4116, 46.2222, 45.6439, 46.2122]
WILDER_RSI = [70.53, 66.32, 66.55, 69.41, 66.36, 57.97, 62.93]   # строки 14 … 20


def test_rsi_wilder_reference():
    out = rsi(pd.Series(WILDER_CLOSE), 14)
    assert out.iloc[:14].isna().all()                  # 14 изменений нужно для первого значения
    assert out.iloc[14:].round(2).tolist() == pytest.approx(WILDER_RSI, abs=0.01)


def test_rsi_differs_from_sma_version():
    # SMA-версия: среднее окна вместо сглаживания 1/n. Первое значение то же, дальше расходятся
    close = pd.Series(100 + np.random.default_rng(1).normal(size=60).cumsum())
    ch = close.diff()
    sma_rsi = 100 - 100 / (1 + ch.clip(lower=0).rolling(14).mean() / (-ch).clip(lower=0).rolling(14).mean())
    assert sma_rsi.iloc[14] == pytest.approx(rsi(close, 14).iloc[14])   # первое значение совпадает
    assert (sma_rsi - rsi(close, 14)).abs().iloc[15:].max() > 5         # дальше — заметно


def test_rsi_edge_cases():
    up = rsi(pd.Series([1.0, 2, 3, 4]), 2)
    assert up.iloc[2:].tolist() == [100.0, 100.0]
    flat = rsi(pd.Series([5.0, 5, 5, 5]), 2)
    assert flat.iloc[2:].tolist() == [50.0, 50.0]


def test_sma_ema_wilder_by_hand():
    x = pd.Series([1.0, 2, 3, 4, 5])
    assert sma(x, 3).tolist()[2:] == [2.0, 3.0, 4.0]
    # EMA(3): alpha 0.5; старт SMA(1,2,3) = 2 -> 2 + 0.5×(4−2) = 3 -> 3 + 0.5×(5−3) = 4
    assert ema(x, 3).tolist()[2:] == [2.0, 3.0, 4.0]
    # Уайлдер(2): alpha 0.5; старт (1+2)/2 = 1.5 -> 2.25 -> 3.125 -> 4.0625
    assert wilder(x, 2).tolist()[1:] == [1.5, 2.25, 3.125, 4.0625]
    assert wilder(pd.Series([1.0, np.nan]), 3).isna().all()            # мало данных — только NaN


def test_true_range_and_atr():
    h = pd.Series([10.0, 12, 11])
    lo = pd.Series([8.0, 9, 7])
    c = pd.Series([9.0, 11, 8])
    # TR: 2; max(3, |12−9|, |9−9|) = 3; max(4, |11−11|, |7−11|) = 4
    assert true_range(h, lo, c).tolist() == [2.0, 3.0, 4.0]
    assert atr(h, lo, c, 2).tolist()[1:] == [2.5, 3.25]


def test_adx_trend_is_high_and_range_is_low():
    n = 60
    trend = pd.Series(np.arange(n, dtype=float))
    a_trend = adx(trend + 1, trend - 1, trend, 14)
    zigzag = pd.Series([100.0 + (i % 2) for i in range(n)])
    a_flat = adx(zigzag + 1, zigzag - 1, zigzag, 14)
    assert a_trend.iloc[:27].isna().all() and a_trend.iloc[27:].notna().all()   # 2×14 − 1 строк прогрева
    assert a_trend.iloc[-1] > 90 and a_flat.iloc[-1] < 20


def test_ibs():
    out = ibs(pd.Series([10.0, 5]), pd.Series([0.0, 5]), pd.Series([2.5, 5]))
    assert out.tolist() == [0.25, 0.5]                 # high == low -> 0.5


def test_indicators_ignore_future():
    rng = np.random.default_rng(3)
    c = pd.Series(100 + rng.normal(size=80).cumsum())
    h, lo = c + 1, c - 1
    changed = c.copy()
    changed.iloc[60:] += 50                            # подменяем «будущее»
    for f in (lambda s: rsi(s, 14), lambda s: ema(s, 9), lambda s: adx(s + 1, s - 1, s, 14)):
        pd.testing.assert_series_equal(f(c).iloc[:60], f(changed).iloc[:60])
    assert atr(h, lo, c, 14).iloc[:60].equals(atr(h, lo, changed, 14).iloc[:60])


def test_session_vwap_by_hand_and_daily_reset():
    bars = pd.DataFrame({
        "trade_date": pd.to_datetime(["2019-05-16"] * 2 + ["2019-05-17"]),
        "high": [10.0, 20.0, 50.0], "low": [10.0, 20.0, 50.0], "close": [10.0, 20.0, 50.0],
        "volume": [1, 3, 2],
    })
    vwap, sigma = session_vwap(bars)
    # день 1: (10×1 + 20×3) / 4 = 17.5; σ² = (100×1 + 400×3)/4 − 17.5² = 325 − 306.25 = 18.75
    assert vwap.tolist() == [10.0, 17.5, 50.0]          # новый день — заново
    assert sigma.iloc[1] == pytest.approx(np.sqrt(18.75))
    assert sigma.iloc[0] == 0 and sigma.iloc[2] == 0
    vwap_c, _ = session_vwap(bars.assign(high=bars["high"] + 3), price="close")
    assert vwap_c.tolist() == [10.0, 17.5, 50.0]        # по close high не участвует
