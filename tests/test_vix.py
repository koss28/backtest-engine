"""Тесты vix.py на маленьком CSV в tmp_path."""
import numpy as np
import pandas as pd
import pytest

from vix import load_vix, vix_on_days

CSV = """DATE,OPEN,HIGH,LOW,CLOSE
01/02/2019,19.00,20.00,18.00,19.50
01/03/2019,20.00,25.00,19.50,24.00
01/04/2019,23.00,23.50,21.00,21.50
"""


def write(tmp_path, text):
    p = tmp_path / "vix.csv"
    p.write_text(text)
    return p


def test_load_vix_month_first(tmp_path):
    v = load_vix(write(tmp_path, CSV))
    assert v.index[0] == pd.Timestamp("2019-01-02")              # 2 января, не 1 февраля
    assert v.loc["2019-01-03", "close"] == 24.0
    assert list(v.columns) == ["open", "high", "low", "close"]


def test_load_vix_rejects_bad_files(tmp_path):
    with pytest.raises(ValueError):
        load_vix(write(tmp_path, CSV.replace("DATE", "Date")))
    with pytest.raises(ValueError):
        load_vix(write(tmp_path, CSV + "01/03/2019,1,1,1,1\n"))     # дубль даты


def test_vix_on_days_prev_close_by_es_days(tmp_path):
    v = load_vix(write(tmp_path, CSV))
    # ES-дни: 2019-01-03 и 2019-01-04 + день без VIX 2019-01-07
    out = vix_on_days(v, pd.to_datetime(["2019-01-03", "2019-01-04", "2019-01-07"]))
    assert out["close"].tolist()[:2] == [24.0, 21.5] and np.isnan(out["close"].iloc[2])
    assert np.isnan(out["prev_close"].iloc[0])                    # вчерашнего ES-дня в списке нет
    assert out["prev_close"].iloc[1] == 24.0
