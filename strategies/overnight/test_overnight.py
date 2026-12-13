"""Тесты S07 overnight: каждый день вход на закрытии, выход на открытии."""
import pandas as pd

from strategies.overnight.signals import overnight
from tests.minute_bars import make_daily


def test_every_day_in_at_close_out_at_open():
    out = overnight(make_daily([100, 101, 102]))
    assert out["pos_close"].tolist() == [1.0, 1.0, 1.0] and out["pos_open"].tolist() == [0.0, 0.0, 0.0]


def test_weekday_holiday_and_trend_filters():
    d = make_daily([100.0] * 10, start="2019-01-07")      # пн 07.01 … пт 18.01
    fridays = overnight(d, weekdays=[4])["pos_close"]
    assert fridays[fridays == 1].index.strftime("%m-%d").tolist() == ["01-11", "01-18"]
    holiday = overnight(d.drop(pd.Timestamp("2019-01-10")), pre_holiday_only=True)["pos_close"]
    # ср 09.01: следующий торговый день пт 11.01 (чт «праздник») -> берём; пт 11.01 -> пн 14.01 — обычно
    assert holiday[holiday == 1].index.strftime("%m-%d").tolist() == ["01-09"]
    rising = make_daily([100, 99, 101, 102])
    assert overnight(rising, trend_sma=2)["pos_close"].tolist() == [0.0, 0.0, 1.0, 1.0]
