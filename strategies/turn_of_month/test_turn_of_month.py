"""Тесты S06 Turn of the Month: счёт по торговым дням."""
import pandas as pd

from strategies.turn_of_month.signals import turn_of_month
from tests.minute_bars import make_daily


def test_enter_n_before_exit_n_after():
    # Январь 2019: последний будний день — чт 31.01; n_before = 2 -> вход на закрытии вт 29.01.
    # Февраль: 1-й пт 01.02, 2-й пн 04.02, 3-й вт 05.02 -> выход.
    d = make_daily([100.0] * len(pd.bdate_range("2019-01-01", "2019-02-28")))
    out = turn_of_month(d)["pos_close"].dropna()
    assert out.loc["2019-01-29"] == 1.0 and out.loc["2019-02-05"] == 0.0
    assert out.loc["2019-02-26"] == 1.0                    # следующий вход: 28.02 − 2 торговых дня


def test_trading_days_not_calendar_and_trend_filter():
    d = make_daily([100.0] * len(pd.bdate_range("2019-01-01", "2019-02-28")))
    d = d.drop(pd.Timestamp("2019-01-30"))                # «праздник» 30.01 -> вход сдвигается на 28.01
    out = turn_of_month(d)["pos_close"].dropna()
    assert out.loc["2019-01-28"] == 1.0
    # Фильтр тренда: цена постоянна, close > SMA ложно -> входов нет, остаются только выходы (0)
    assert turn_of_month(d, trend_sma=3)["pos_close"].max() == 0
