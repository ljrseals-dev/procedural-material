from __future__ import annotations
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable
import numpy as np
from .generator import MaterialMaps
from .families import generate_family, FAMILIES
from .effects import snow_mask, moss_mask, normal_map, blend
from .generator import ambient_occlusion_from_height


@dataclass
class MaterialRecipe:
    name: str = "stone"
    size: int = 256
    seed: int = 42
    tileable: bool = False
    texel_size: float | None = None
    params: dict[str, Any] = field(default_factory=dict)
    layers: list[dict[str, Any]] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> "MaterialRecipe":
        data = json.loads(text)
        allowed = {f for f in cls.__dataclass_fields__}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"unknown recipe fields: {sorted(unknown)}")
        return cls(**data)


def save_recipe(recipe: MaterialRecipe, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(recipe.to_json())
    return p


def load_recipe(path: str | Path) -> MaterialRecipe:
    return MaterialRecipe.from_json(Path(path).read_text())


# Node registry: each node takes MaterialMaps + params and returns MaterialMaps.
NodeFn = Callable[[MaterialMaps, dict[str, Any], int, bool, float | None], MaterialMaps]
RECIPE_NODES: dict[str, NodeFn] = {}


def register_node(name: str, fn: NodeFn) -> None:
    if name in RECIPE_NODES:
        raise ValueError(f"node {name!r} already registered")
    RECIPE_NODES[name] = fn


def _node_snow(maps: MaterialMaps, params: dict[str, Any],
               size: int, tileable: bool, texel_size: float | None) -> MaterialMaps:
    coverage = float(params.get("coverage", 0.6))
    opacity = float(params.get("opacity", 0.8))
    snow = snow_mask(maps.height, coverage=coverage, texel_size=texel_size,
                     periodic=tileable)
    alpha = np.clip(snow * opacity, 0.0, 1.0)
    snow_color = np.array(params.get("color", [0.83, 0.88, 0.94]), dtype=np.float64)
    albedo = blend(maps.albedo, np.broadcast_to(snow_color, maps.albedo.shape), alpha)
    roughness = np.clip(maps.roughness + 0.08 * snow, 0.0, 1.0)
    return MaterialMaps(albedo, maps.normal, roughness, maps.height,
                        np.clip(maps.snow + snow, 0.0, 1.0), maps.moss,
                        metallic=maps.metallic, ambient_occlusion=maps.ambient_occlusion)


def _node_moss(maps: MaterialMaps, params: dict[str, Any],
               size: int, tileable: bool, texel_size: float | None) -> MaterialMaps:
    density = float(params.get("density", 0.4))
    seed_field = params.get("seed_field", "height")
    field = maps.height if seed_field == "height" else maps.albedo.mean(axis=-1)
    moss = moss_mask(maps.height, field, density=density,
                     texel_size=texel_size, periodic=tileable)
    moss_color = np.array(params.get("color", [0.19, 0.31, 0.16]), dtype=np.float64)
    albedo = blend(maps.albedo, np.broadcast_to(moss_color, maps.albedo.shape), moss)
    roughness = np.clip(maps.roughness + 0.1 * moss, 0.0, 1.0)
    return MaterialMaps(albedo, maps.normal, roughness, maps.height,
                        maps.snow, np.clip(maps.moss + moss, 0.0, 1.0),
                        metallic=maps.metallic, ambient_occlusion=maps.ambient_occlusion)


def _node_normal(maps: MaterialMaps, params: dict[str, Any],
                 size: int, tileable: bool, texel_size: float | None) -> MaterialMaps:
    strength = float(params.get("strength", 5.0))
    normals = normal_map(maps.height, strength=strength,
                         texel_size=texel_size, periodic=tileable)
    return MaterialMaps(maps.albedo, normals, maps.roughness, maps.height,
                        maps.snow, maps.moss, metallic=maps.metallic,
                        ambient_occlusion=maps.ambient_occlusion)


def _node_ao(maps: MaterialMaps, params: dict[str, Any],
             size: int, tileable: bool, texel_size: float | None) -> MaterialMaps:
    radius = int(params.get("radius", 4))
    strength = float(params.get("strength", 1.5))
    ao = ambient_occlusion_from_height(maps.height, radius=radius,
                                       strength=strength, periodic=tileable)
    return MaterialMaps(maps.albedo, maps.normal, maps.roughness, maps.height,
                        maps.snow, maps.moss, metallic=maps.metallic,
                        ambient_occlusion=ao)


register_node("snow", _node_snow)
register_node("moss", _node_moss)
register_node("normal", _node_normal)
register_node("ao", _node_ao)


def evaluate_recipe(recipe: MaterialRecipe) -> MaterialMaps:
    if recipe.size < 16:
        raise ValueError("size must be at least 16")
    if recipe.name not in FAMILIES:
        raise ValueError(f"unknown family {recipe.name!r}")
    base = generate_family(recipe.name, size=recipe.size, seed=recipe.seed,
                           tileable=recipe.tileable,
                           texel_size=recipe.texel_size, **recipe.params)
    maps = base
    for i, layer in enumerate(recipe.layers):
        if "node" not in layer:
            raise ValueError(f"layer {i} missing 'node'")
        node_name = layer["node"]
        if node_name not in RECIPE_NODES:
            raise ValueError(f"unknown node {node_name!r}")
        params = layer.get("params", {})
        if not isinstance(params, dict):
            raise ValueError(f"layer {i} params must be a dict")
        maps = RECIPE_NODES[node_name](maps, params, recipe.size,
                                       recipe.tileable, recipe.texel_size)
    return maps
