from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FEPCrossProtocol:
    source_cities: tuple[str, ...] = ("宜宾", "伦敦", "武汉")
    target_city: str = "北京"
    lag: int = 24
    pre_len: int = 24
    seed: int = 2026
    graph_mode: str = "distance"
    graph_k: int = 8

