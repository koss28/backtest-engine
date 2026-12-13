"""Тесты S05 таймер Фабера: месяцы с постоянной ценой, посчитано руками."""
import numpy as np
import pandas as pd
import pytest

from strategies.faber_timer.signals import faber_timer
from tests.minute_bars import make_daily


def four_months():
    # янв 100, фев 110, мар 90, апр 120 (каждый будний день месяца)
    idx = pd.bdate_range("2019-01-01", "2019-04-30")
    level = {1: 100, 2: 110, 3: 90, 4: 120}
    return make_daily([level[d.month] for d in idx])


def test_monthly_last_day_sma2():
    out = faber_timer(four_months(), sma_months=2)["pos_close"].dropna()
    # SMA(2) месячных закрытий: фев 105 (110 > 105 -> лонг), мар 100 (90 < 100 -> выход), апр 105 (120 -> лонг)
    assert out.index.strftime("%m-%d").tolist() == ["02-28", "03-29", "04-30"]
    assert out.tolist() == [1.0, 0.0, 1.0]


def test_buffer_rebalance_day_and_daily_rule():
    # Буфер 15%: в марте 90 > 100 × 0.85 = 85 -> НЕ выходим
    assert faber_timer(four_months(), sma_months=2, buffer=0.15)["pos_close"].dropna().tolist() == [1.0, 1.0]
    # 1-й торговый день месяца: те же уровни -> те же решения, но в первые дни месяцев
    out = faber_timer(four_months(), sma_months=2, rebalance_day=1)["pos_close"].dropna()
    assert out.index.strftime("%m-%d").tolist() == ["02-01", "03-01", "04-01"]
    daily = faber_timer(four_months(), rule="daily", sma_days=3)["pos_close"]
    assert daily.loc["2019-02-01"] == 1.0 and daily.loc["2019-03-01"] == 0.0
    with pytest.raises(ValueError):
        faber_timer(four_months(), rule="weekly")
