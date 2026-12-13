"""Каждая запись каждого strategies/*/variants.json проходит путь «сигнал -> исполнение» без ошибок.

Только синтетические данные (случайное блуждание): это проверка того, что вариант настроен правильно,
а НЕ запуск стратегии. Доходность здесь не смотрим.
"""
import numpy as np
import pandas as pd
import pytest

from execution import run_trades
from execution_daily import run_daily, roll_jumps
from execution_positions import run_positions
from resample import daily_rth
from variants import all_variants, signal_function, exec_config, load_family
from tests.minute_bars import random_days, make_daily

VARIANTS = all_variants()
MINUTES = random_days(20, seed=11)            # 20 дней: хватает на σ за 14 дней (S09)


def synthetic_daily(n=260, seed=12):
    rng = np.random.default_rng(seed)
    closes = 2800 + np.cumsum(rng.normal(0, 10, size=n))
    vix = 15 + np.abs(np.cumsum(rng.normal(0, 1, size=n)))
    return make_daily(closes, vix_open=vix, vix_high=vix + 1, vix_low=vix - 1, vix_close=vix)


DAILY = synthetic_daily()


def test_every_family_folder_has_variants():
    assert len({family for family, _, _ in VARIANTS}) == 18
    ids = [vid for _, vid, _ in VARIANTS]
    assert len(ids) == len(set(ids))                       # id вариантов уникальны во всём проекте


@pytest.mark.parametrize("family, vid, variant", VARIANTS, ids=[v[1] for v in VARIANTS])
def test_variant_runs_end_to_end(family, vid, variant):
    func = signal_function(family, variant)
    cfg = exec_config(variant)
    if variant["mode"] == "C":
        pos = func(DAILY, **variant["signal"])
        assert list(pos.columns) == ["pos_open", "pos_close"] and pos.index.equals(DAILY.index)
        trades, pnl = run_daily(DAILY, pos, pd.Series(dtype=float), cfg)
        assert len(pnl) == len(DAILY)
    else:
        sig = func(MINUTES, **variant["signal"])
        assert sig.index.equals(MINUTES.index)
        runner = run_trades if variant["mode"] == "A" else run_positions
        trades, skipped = runner(MINUTES, sig, cfg)
    assert variant["status"] in ("draft", "fixed")


def test_real_daily_pipeline_on_minutes():
    # Режим C на дневных барах, собранных из минуток, с роллом: тот же путь, что на настоящих данных
    bars = random_days(30, seed=13, roll_on=10)
    daily = daily_rth(bars)
    v = load_family("overnight")["h107_every_night"]
    trades, _ = run_daily(daily, signal_function("overnight", v)(daily), roll_jumps(bars), exec_config(v))
    assert trades["rolls"].sum() == 1                      # одна ночь через смену контракта


def test_bad_mode_rejected():
    with pytest.raises(ValueError):
        exec_config({"mode": "Z"})
