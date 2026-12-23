"""Compatibility shim over graph.py.

`MaterialRecipe` is now a `MaterialGraph`; `layers` sugar is converted to a
linear graph. Prefer importing from `marbles_math.graph` in new code.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .graph import (
    MaterialGraph, GraphNode, NODE_REGISTRY, register_node,
    evaluate_graph, save_graph, load_graph, validate_graph,
)


@dataclass
class MaterialRecipe:
    name: str = "stone"
    size: int = 256
    seed: int = 42
    tileable: bool = False
    texel_size: float | None = None
    params: dict[str, Any] = field(default_factory=dict)
    layers: list[dict[str, Any]] = field(default_factory=list)

    def to_graph(self) -> MaterialGraph:
        data = {
            "name": self.name, "size": self.size, "seed": self.seed,
            "tileable": self.tileable, "texel_size": self.texel_size,
            "params": self.params, "layers": self.layers,
        }
        return MaterialGraph.from_legacy(data)


def evaluate_recipe(recipe: MaterialRecipe):
    return evaluate_graph(recipe.to_graph())


def save_recipe(recipe: MaterialRecipe, path: str | Path) -> Path:
    return save_graph(recipe.to_graph(), path)


def load_recipe(path: str | Path) -> MaterialRecipe:
    g = load_graph(path)
    layers = []
    for n in g.nodes:
        if n.type == "source":
            continue
        layers.append({"node": n.type, "params": dict(n.params)})
    return MaterialRecipe(name=g.family, size=g.size, seed=g.seed,
                          tileable=g.tileable, texel_size=g.texel_size,
                          params=dict(g.params), layers=layers)


RECIPE_NODES = NODE_REGISTRY
