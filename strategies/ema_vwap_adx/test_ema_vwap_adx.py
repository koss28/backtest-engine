"""Тесты S17 на минутных барах (minutes = 1, EMA 2/3, ADX(2), ATR(2) для краткости).

 стр. ts    close  EMA2    EMA3    ADX   ATR
  3   9:34  99.5   99.42   99.50   50.0  1.0   EMA2 < EMA3 — нет
  4   9:35  100.0  99.81   99.75   50.0  1.0   всё выполнено (VWAP = 99.6) -> СИГНАЛ, стоп 100 − 1.5 × 1 = 98.5
  5   9:36  100.5  100.27  100.12  62.5  1.0   условия верны, но сигнал только первый за день
"""
import pytest

from strategies.ema_vwap_adx.signals import ema_vwap_adx
from tests.minute_bars import make_bars

CLOSES = [100, 99.5, 99, 99.5, 100, 100.5, 101, 101.5, 102, 102.5, 103, 103.5]
ARGS = dict(fast=2, slow=3, adx_len=2, adx_min=20, atr_len=2, start="09:31", minutes=1)


def bars():
    return make_bars([(p, p + 0.5, p - 0.5, p) for p in CLOSES], "2019-05-16 09:31")


def signal_rows(out):
    return out.index[out["signal"] == 1].tolist()


def test_first_bar_with_all_conditions():
    out = ema_vwap_adx(bars(), **ARGS)
    assert signal_rows(out) == [4] and out["stop"].iloc[4] == pytest.approx(98.5)
    assert out["stop"].drop(index=4).isna().all()


def test_window_and_adx_threshold_shift_signal():
    assert signal_rows(ema_vwap_adx(bars(), **dict(ARGS, start="09:36"))) == [5]
    assert signal_rows(ema_vwap_adx(bars(), **dict(ARGS, adx_min=60))) == [5]       # ADX 62.5 на стр.5


def test_filters_without_history_block():
    # 15м: до 9:45 закрытого 15-минутного бара нет; дневной фильтр: вчерашнего дня нет
    out15 = ema_vwap_adx(bars(), **dict(ARGS, trend15=True))
    assert signal_rows(out15) == []
    assert signal_rows(ema_vwap_adx(bars(), **dict(ARGS, daily_sma=1))) == []
