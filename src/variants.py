"""Варианты стратегий из strategies/<семейство>/variants.json -> функция сигнала, режим, параметры.

Формат записи (id варианта -> описание):
  "h110_orb5": {
    "card": "h110_orb_candle.md",     карточка с правилами и журналом
    "mode": "A",                      A — execution.run_trades, B — execution_positions.run_positions,
                                      C — execution_daily.run_daily (дневные бары resample.daily_rth)
    "function": "orb_candle",         функция в signals.py семейства
    "signal": {"minutes": 5},         параметры функции сигнала
    "exec": {"target_r": 10},         поверх ES_COSTS: target_r, exit_at, издержки
    "needs_vix": false,               (необязательно) режим C: добавить колонки VIX
    "status": "draft"                 draft — параметры НЕ зафиксированы владельцем; fixed — зафиксированы
  }
Новый вариант = новая запись. Каждый запуск варианта на данных — строка в hypotheses/REGISTRY.md.
"""
import importlib
import json
from pathlib import Path

from execution import ES_COSTS

STRATEGIES_DIR = Path(__file__).resolve().parent.parent / "strategies"
MODES = ("A", "B", "C")


def load_family(family):
    """Все варианты семейства: словарь id -> описание."""
    with open(STRATEGIES_DIR / family / "variants.json", encoding="utf-8") as f:
        return json.load(f)


def all_variants():
    """Список (семейство, id, описание) по всем папкам strategies/*/variants.json."""
    out = []
    for path in sorted(STRATEGIES_DIR.glob("*/variants.json")):
        for vid, v in load_family(path.parent.name).items():
            out.append((path.parent.name, vid, v))
    return out


def signal_function(family, variant):
    """Функция сигнала варианта (из strategies/<семейство>/signals.py)."""
    module = importlib.import_module(f"strategies.{family}.signals")
    return getattr(module, variant["function"])


def exec_config(variant):
    """Издержки ES по умолчанию + настройки исполнения варианта."""
    if variant["mode"] not in MODES:
        raise ValueError(f"неизвестный режим исполнения: {variant['mode']}")
    return dict(ES_COSTS, **variant.get("exec", {}))
