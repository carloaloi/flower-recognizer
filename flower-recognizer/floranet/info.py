"""Schede descrittive delle specie (nome italiano, scientifico, famiglia, note)."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

_HERE = Path(__file__).parent

IRIS_INFO: Dict[str, Dict[str, str]] = {
    "setosa": {"nome": "Iris setosa", "scientifico": "Iris setosa", "famiglia": "Iridaceae",
               "nota": "Petali piccoli: si riconosce quasi sempre dalle sole misure del petalo."},
    "versicolor": {"nome": "Iris versicolor", "scientifico": "Iris versicolor", "famiglia": "Iridaceae",
                   "nota": "Misure intermedie: a volte confondibile con la virginica."},
    "virginica": {"nome": "Iris virginica", "scientifico": "Iris virginica", "famiglia": "Iridaceae",
                  "nota": "Petali e sepali più grandi delle altre due specie."},
}


@lru_cache(maxsize=1)
def _data() -> dict:
    return json.loads((_HERE / "flower_info.json").read_text(encoding="utf-8"))


def oxford_order() -> List[str]:
    return list(_data()["oxford102_order"])


def species_info(key: str) -> Dict[str, str]:
    """Scheda per una specie; per le specie personalizzate usa il nome della cartella."""
    info = _data()["specie"].get(key)
    if info:
        return dict(info)
    return {"nome": key, "scientifico": "—", "famiglia": "—", "nota": "Specie aggiunta da te."}
