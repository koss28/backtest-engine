"""Тесты S01 RSI(2) на рядах, посчитанных руками."""
import numpy as np
import pytest

from strategies.rsi2.signals import rsi2
from tests.minute_bars import make_daily

NAN = np.nan
# RSI(2) Уайлдера: стр.2 = 0 (два падения); стр.3: прирост 0.5 / убыток 0.5 -> 50;
# стр.4: 0.75 / 0.25 -> 75; стр.5: 0.875 / 0.125 -> 87.5 (> 80 — выход)
CLOSES = [10, 9, 8, 9, 10, 11]


def test_variant_a_rsi_entry_and_exit():
    out = rsi2(make_daily(CLOSES))
    assert np.array_equal(out["pos_close"].to_numpy(), [NAN, NAN, 1, NAN, NAN, 0], equal_nan=True)
    assert out["pos_open"].isna().all()


def test_variant_b_sma_exit_and_filters():
    # Выход: close > SMA(2). Стр.3: 9 > (8 + 9)/2 = 8.5 -> выход сразу на следующий день
    out = rsi2(make_daily(CLOSES), exit_rule="sma", exit_sma=2, below_sma=2)
    assert np.array_equal(out["pos_close"].to_numpy(), [NAN, NAN, 1, 0, 0, 0], equal_nan=True)
    # Фильтр тренда: close 8 < SMA(3) = 9 -> входа нет
    assert rsi2(make_daily(CLOSES), trend_sma=3)["pos_close"].max() == 0


def test_next_open_slot_and_bad_rule():
    out = rsi2(make_daily(CLOSES), slot="next_open")
    assert out["pos_open"].iloc[3] == 1.0 and out["pos_close"].isna().all()
    with pytest.raises(ValueError):
        rsi2(make_daily(CLOSES), exit_rule="time")
