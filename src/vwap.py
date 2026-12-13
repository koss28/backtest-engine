"""Сессионный VWAP и полосы σ по барам RTH. Сбрасывается в начале каждого торгового дня (9:30).

Значение на баре t включает сам бар t -> известно в ts бара t (его закрытие), не раньше.
"""
import numpy as np


def session_vwap(bars, price="hlc3"):
    """VWAP и объёмно-взвешенное σ цены вокруг VWAP с начала RTH дня.

    bars — минутные (или N-минутные) бары RTH с колонками trade_date, high, low, close, volume.
    price: 'hlc3' = (high + low + close) / 3 (типичная цена) или 'close'.
    Возвращает (vwap, sigma) — Series с индексом bars.
    """
    if price == "hlc3":
        p = (bars["high"] + bars["low"] + bars["close"]) / 3
    else:
        p = bars["close"]
    v = bars["volume"].astype(float)
    day = bars["trade_date"]
    # РИСК: look-ahead. Только накопленные суммы С НАЧАЛА дня до текущего бара — не groupby().sum() за день.
    cum_v = v.groupby(day).cumsum()
    cum_pv = (p * v).groupby(day).cumsum()
    cum_p2v = (p * p * v).groupby(day).cumsum()
    vwap = cum_pv / cum_v
    # Дисперсия = E[p²] − (E[p])², взвешенно по объёму; отрицательный ноль от округления -> 0
    var = (cum_p2v / cum_v - vwap * vwap).clip(lower=0)
    return vwap, np.sqrt(var)
