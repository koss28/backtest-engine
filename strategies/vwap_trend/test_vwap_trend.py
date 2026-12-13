"""Тесты S13 VWAP trend: объём одинаковый, high = low = close -> VWAP = среднее close."""
import numpy as np

from strategies.vwap_trend.signals import vwap_trend
from tests.minute_bars import make_bars

NAN = np.nan


def bars():
    # ts 9:31 … 9:36: close 100, 100, 100, 100, 101, 99
    # VWAP в 9:35 = 501 / 5 = 100.2 (101 выше -> лонг); в 9:36 = 600 / 6 = 100 (99 ниже -> шорт)
    return make_bars([(p, p, p, p) for p in [100, 100, 100, 100, 101, 99]], "2019-05-16 09:31")


def test_side_of_vwap_from_first_entry():
    out = vwap_trend(bars())
    assert np.array_equal(out["position"].to_numpy(), [NAN] * 4 + [1, -1], equal_nan=True)
    assert out["stop"].isna().all()


def test_every_min_dev_long_only():
    assert np.array_equal(vwap_trend(bars(), every=5)["position"].to_numpy(), [NAN] * 4 + [1, NAN], equal_nan=True)
    # min_dev 1%: 101 < 100.2 × 1.01 = 101.2 -> не лонг; 99 > 100 × 0.99 -> не шорт
    assert vwap_trend(bars(), min_dev=0.01)["position"].isna().all()
    assert vwap_trend(bars(), long_only=True)["position"].iloc[5] == 0.0
