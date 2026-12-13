"""Тесты S16 на минутных барах (minutes = 1, RSI(2), k = 1, setup_bars = 2 для краткости).

Сценарий (VWAP и σ при равном объёме и high = low = close):
 стр.  close  VWAP    VWAP−σ  RSI(2)
  5    96     99.33   97.84   0      <- растяжение (96 < 97.84)
  6    95     98.71   96.66   0      <- растяжение
  7    97     98.50   96.50   57.1   <- RSI пересёк 30 снизу вверх -> ВХОД; стоп = минимум дня 95 × 0.999
  8    99     98.56   96.66   80.0   <- close >= VWAP -> выход
"""
import numpy as np
import pytest

from strategies.vwap_reversion.signals import vwap_reversion
from tests.minute_bars import make_bars

CLOSES = [100, 100, 100, 100, 100, 96, 95, 97, 99, 100.5, 101]
ARGS = dict(k=1, rsi_len=2, rsi_level=30, setup_bars=2, start="09:31", minutes=1)


def bars(closes):
    return make_bars([(p, p, p, p) for p in closes], "2019-05-16 09:31")


def test_long_entry_after_stretch_and_rsi_cross():
    out = vwap_reversion(bars(CLOSES), **ARGS)
    assert out["position"].iloc[7] == 1.0 and out["stop"].iloc[7] == pytest.approx(95 * 0.999)
    assert out["position"].iloc[8] == 0.0                       # цель — возврат к VWAP
    assert out["stop"].drop(index=7).isna().all()


def test_window_cross_required_and_k():
    assert (vwap_reversion(bars(CLOSES), **dict(ARGS, start="09:40"))["position"] != 1).all()   # вход 9:38 вне окна
    # Растяжение на стр.5–7 (RSI = 0 всё время) — входа нет, пока RSI не пересечёт 30: вход ровно на стр.8
    slow = [100] * 5 + [96, 95.9, 95.8, 98, 99]
    out = vwap_reversion(bars(slow), **ARGS)
    assert out.index[out["position"] == 1].tolist() == [8]
    # k = 3: растяжения нет вовсе -> входов нет
    assert (vwap_reversion(bars(CLOSES), **dict(ARGS, k=3))["position"] != 1).all()


def test_short_mirror_and_bad_direction():
    mirrored = [200 - p for p in CLOSES]
    out = vwap_reversion(bars(mirrored), **dict(ARGS, direction="short"))
    assert out["position"].iloc[7] == -1.0 and out["stop"].iloc[7] == pytest.approx(105 * 1.001)
    assert out["position"].iloc[8] == 0.0
    with pytest.raises(ValueError):
        vwap_reversion(bars(CLOSES), **dict(ARGS, direction="both"))
    assert np.isnan(out["stop"].iloc[0])
