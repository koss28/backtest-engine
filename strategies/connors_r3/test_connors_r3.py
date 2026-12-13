"""Тесты S04 Connors R3: условие «три дня подряд» на синтетическом ряду."""
import numpy as np

from strategies.connors_r3.signals import connors_r3
from tests.minute_bars import make_daily

NAN = np.nan
# RSI(2): [nan, nan, 50, 33.33, 20, 7.69, 3.45, 2.22, 68.79, 88.92, 95.16]
# стр.5: 50 (< 60) -> 33.33 -> 20 -> 7.69 — три снижения подряд и < 10 -> вход; стр.9: 88.92 > 70 -> выход
CLOSES = [50, 49, 50, 49.5, 49, 48, 47, 46.5, 48, 50, 52]


def test_three_falling_days_entry_and_exit():
    out = connors_r3(make_daily(CLOSES), trend_sma=None)
    expected = [NAN] * 5 + [1, NAN, NAN, NAN, 0, NAN]
    assert np.array_equal(out["pos_close"].to_numpy(), expected, equal_nan=True)


def test_start_must_be_below_first_threshold():
    # Порог 40: старт с 50 не годится; со стр.3 (33.33 < 40): 33.33 -> 20 -> 7.69 -> 3.45 — вход на стр.6
    out = connors_r3(make_daily(CLOSES), trend_sma=None, first_below=40)["pos_close"]
    assert out.first_valid_index() == out.index[6]
    # Порог 5: ни одна тройка снижений не начинается ниже 5 -> входов нет
    assert connors_r3(make_daily(CLOSES), trend_sma=None, first_below=5)["pos_close"].isna().all()
    assert connors_r3(make_daily(CLOSES), trend_sma=2)["pos_close"].isna().all()   # ниже SMA(2) — нет


def test_scale_in_second_contract_once():
    # стр.6: close 47 < цены первого входа 48 -> второй контракт; стр.7 46.5 — больше не докупаем
    out = connors_r3(make_daily(CLOSES), trend_sma=None, scale_in=True)
    expected = [NAN] * 5 + [1, 2, NAN, NAN, 0, NAN]
    assert np.array_equal(out["pos_close"].to_numpy(), expected, equal_nan=True)
