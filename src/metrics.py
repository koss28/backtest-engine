"""Метрики по таблице сделок (выход execution.run_trades).

Всё в $ на 1 контракт (колонка pnl_usd: проскальзывание и комиссия уже вычтены).
Без процентов от капитала и без реинвестирования. Sharpe пока не считаем (решение 2026-12-14).
"""
import numpy as np
import pandas as pd


def equity(trades):
    """Накопленный pnl_usd по порядку выхода. Точка 0 — капитал до первой сделки (0 $).

    Индекс: 0, 1, ..., n (номер сделки; 0 — старт).
    """
    # РИСК: присваивание после sort. Без "t =" сортировка ничего не меняет.
    t = trades.sort_values("exit_bar_ts")
    eq = pd.concat([pd.Series([0.0]), t["pnl_usd"].cumsum()], ignore_index=True)
    return eq


def max_drawdown(eq):
    """Самое глубокое падение кривой от предыдущего пика, $ (число <= 0)."""
    peak = eq.cummax()                 # лучший результат на каждый момент
    return float((eq - peak).min())


def summary(trades, skipped=None):
    """Сводка по сделкам (Series). skipped — пропущенные сигналы из run_trades: число по причинам."""
    pnl = trades["pnl_usd"]
    n = len(pnl)
    out = {"n_trades": n}
    if n > 0:
        wins = pnl[pnl > 0]            # выигрыш — строго > 0
        losses = pnl[pnl < 0]
        gross_loss = -losses.sum()
        out["win_rate"] = len(wins) / n
        out["avg_usd"] = pnl.mean()
        out["median_usd"] = pnl.median()
        out["total_usd"] = pnl.sum()
        out["avg_win_usd"] = wins.mean() if len(wins) > 0 else np.nan
        out["avg_loss_usd"] = losses.mean() if len(losses) > 0 else np.nan
        # Нет убыточных сделок -> делить не на что: inf, а не ошибка и не «красивое» число
        out["profit_factor"] = wins.sum() / gross_loss if gross_loss > 0 else np.inf
        out["max_dd_usd"] = max_drawdown(equity(trades))
        # t-stat средней: насколько средняя сделка отличается от 0 с учётом разброса и n
        std = pnl.std()                # ddof=1 (выборочное)
        out["t_stat"] = pnl.mean() / std * np.sqrt(n) if n >= 2 and std > 0 else np.nan
        # РИСК: mean() молча пропускает NaN. Средний R — только если стоп есть у ВСЕХ сделок.
        out["avg_r"] = trades["pnl_r"].mean() if trades["pnl_r"].notna().all() else np.nan
    if skipped is not None:
        for reason, count in skipped["reason"].value_counts().sort_index().items():
            out["skipped_" + reason] = int(count)
    return pd.Series(out)


def by_group(trades, key):
    """summary по группам: key = "year" (год trade_date) или имя колонки, например "side".

    Колонки — группы, строки — метрики. Просадка — внутри группы, от 0 в начале группы.
    """
    if key == "year":
        groups = trades["trade_date"].dt.year
    else:
        groups = trades[key]
    cols = {}
    for name, part in trades.groupby(groups):
        cols[name] = summary(part)
    return pd.DataFrame(cols)
