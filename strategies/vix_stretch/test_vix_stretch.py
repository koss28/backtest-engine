"""Тесты S08B VIX над SMA: low и close VIX дня t известны только в 16:15."""
import numpy as np

from strategies.vix_stretch.signals import vix_stretch
from tests.minute_bars import make_daily

NAN = np.nan


def data():
    # SMA(2) VIX close: стр.1 = 10, стр.2 = 12.5, стр.3 = 14.5, стр.4 = 11.5
    # стр.2: low 14 > 12.5 и close 15 >= 1.1 × 12.5 = 13.75 -> вход; стр.4: low 9 < SMA вчера 14.5 -> выход
    return make_daily([100] * 5, vix_close=[10, 10, 15, 14, 9], vix_low=[9, 9, 14, 13, 9])


def test_next_open_slot():
    out = vix_stretch(data(), ma_len=2)["pos_open"]
    assert np.array_equal(out.to_numpy(), [NAN, NAN, NAN, 1, NAN], equal_nan=True)


def test_close_slot_uses_yesterday():
    out = vix_stretch(data(), ma_len=2, slot="close")["pos_close"]
    # всё сдвинуто на день: вход на стр.3 (по VIX стр.2), выход на стр.4 не виден (данные стр.4 — только завтра)
    assert out.iloc[3] == 1.0 and np.isnan(out.iloc[4])
