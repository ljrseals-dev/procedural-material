from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import numpy as np
from .noise import fractal_noise, worley_noise
from .effects import smoothstep, surface_slope, normal_map, blend
from .generator import MaterialMaps, ambient_occlusion_from_height


@dataclass(frozen=True)
class MaterialFamily:
    name: str
    builder: Callable[..., MaterialMaps]
    default_params: dict


def _make(albedo, height, roughness, metallic, seed_mask, normal_strength,
          tileable, texel_size):
    normals = normal_map(height, strength=normal_strength,
                         texel_size=texel_size, periodic=tileable)
    ao = ambient_occlusion_from_height(height, periodic=tileable)
    snow = np.zeros_like(height)
    moss = np.zeros_like(height)
    return MaterialMaps(albedo, normals, roughness, height, snow, moss,
                        metallic=metallic, ambient_occlusion=ao)


def _color_ramp(t: np.ndarray, stops: list[tuple[float, tuple[float, float, float]]]) -> np.ndarray:
    """Piecewise-linear color ramp. `t` in [0,1]. Returns (...,3)."""
    ts = np.array([s[0] for s in stops], dtype=np.float64)
    cs = np.array([s[1] for s in stops], dtype=np.float64)
    out = np.zeros(t.shape + (3,), dtype=np.float64)
    for i in range(3):
        out[..., i] = np.interp(t, ts, cs[:, i])
    return np.clip(out, 0.0, 1.0)


def generate_stone(size: int = 256, seed: int = 42, tileable: bool = False,
                   texel_size: float | None = None,
                   normal_strength: float = 5.0,
                   snow_coverage: float = 0.0, moss_density: float = 0.0) -> MaterialMaps:
    base = fractal_noise(size, seed, octaves=5, tileable=tileable)
    detail = fractal_noise(size, seed + 1, octaves=4, base_cells=7, tileable=tileable)
    f1, edge = worley_noise(size, 6, seed + 2, tileable=tileable)
    cracks = smoothstep(0.0, 0.08, edge)
    height = np.clip(0.65 * base + 0.20 * detail + 0.15 * (1.0 - f1) * cracks, 0.0, 1.0)

    stone = np.array([0.43, 0.34, 0.27])
    variation = (detail - 0.5) * 0.14
    albedo = np.clip(stone[None, None, :] + variation[..., None], 0.0, 1.0)
    albedo *= (0.85 + 0.15 * cracks)[..., None]

    if moss_density > 0.0:
        from .effects import moss_mask
        moss = moss_mask(height, detail, density=moss_density,
                         texel_size=texel_size, periodic=tileable)
        albedo = blend(albedo, np.broadcast_to(np.array([0.19, 0.31, 0.16]), albedo.shape), moss)
    else:
        moss = np.zeros_like(height)

    if snow_coverage > 0.0:
        from .effects import snow_mask
        snow = snow_mask(height, coverage=snow_coverage,
                         texel_size=texel_size, periodic=tileable)
        albedo = blend(albedo, np.broadcast_to(np.array([0.83, 0.88, 0.94]), albedo.shape), snow)
    else:
        snow = np.zeros_like(height)

    roughness = np.clip(0.82 - 0.22 * moss + 0.08 * snow, 0.0, 1.0)
    metallic = np.zeros_like(height)
    normals = normal_map(height, strength=normal_strength,
                         texel_size=texel_size, periodic=tileable)
    ao = ambient_occlusion_from_height(height, periodic=tileable)
    return MaterialMaps(albedo, normals, roughness, height, snow, moss,
                        metallic=metallic, ambient_occlusion=ao)


def generate_wood(size: int = 256, seed: int = 42, tileable: bool = False,
                  texel_size: float | None = None,
                  normal_strength: float = 3.0,
                  plank_count: int = 4) -> MaterialMaps:
    if plank_count < 1:
        raise ValueError("plank_count must be >= 1")
    grain = fractal_noise(size, seed, octaves=4, base_cells=2, tileable=tileable)
    fiber = fractal_noise(size, seed + 1, octaves=5, base_cells=12, tileable=tileable)
    # Rings: sinusoidal in y, warped by grain.
    yy = np.linspace(0.0, float(plank_count) * 2.0 * np.pi, size, endpoint=False)
    rings = 0.5 + 0.5 * np.sin(yy[:, None] + 4.0 * grain)
    height = np.clip(0.6 * rings + 0.3 * fiber + 0.1 * grain, 0.0, 1.0)
    albedo = _color_ramp(height, [
        (0.0, (0.18, 0.10, 0.05)),
        (0.5, (0.42, 0.26, 0.14)),
        (1.0, (0.62, 0.42, 0.24)),
    ])
    roughness = np.clip(0.72 + 0.15 * fiber, 0.0, 1.0)
    metallic = np.zeros_like(height)
    normals = normal_map(height, strength=normal_strength,
                         texel_size=texel_size, periodic=tileable)
    ao = ambient_occlusion_from_height(height, periodic=tileable)
    return MaterialMaps(albedo, normals, roughness, height,
                        np.zeros_like(height), np.zeros_like(height),
                        metallic=metallic, ambient_occlusion=ao)


def generate_metal(size: int = 256, seed: int = 42, tileable: bool = False,
                   texel_size: float | None = None,
                   normal_strength: float = 2.0,
                   base_color: tuple[float, float, float] = (0.72, 0.74, 0.78),
                   metallic: float = 1.0) -> MaterialMaps:
    if not 0.0 <= metallic <= 1.0:
        raise ValueError("metallic must be in [0,1]")
    rng = np.random.default_rng(seed)
    brush = rng.random((size, 1), dtype=np.float64)  # 1D streaks along x
    brush2 = rng.random((1, size), dtype=np.float64)
    micro = fractal_noise(size, seed + 3, octaves=3, base_cells=16, tileable=tileable)
    height = np.clip(0.6 * brush + 0.2 * brush2 + 0.2 * micro, 0.0, 1.0)
    color = np.array(base_color, dtype=np.float64)
    albedo = np.clip(color[None, None, :] + (micro - 0.5)[..., None] * 0.08, 0.0, 1.0)
    roughness = np.clip(0.25 + 0.15 * micro, 0.0, 1.0)
    met = np.full_like(height, metallic)
    normals = normal_map(height, strength=normal_strength,
                         texel_size=texel_size, periodic=tileable)
    ao = ambient_occlusion_from_height(height, periodic=tileable)
    return MaterialMaps(albedo, normals, roughness, height,
                        np.zeros_like(height), np.zeros_like(height),
                        metallic=met, ambient_occlusion=ao)


def generate_ceramic(size: int = 256, seed: int = 42, tileable: bool = False,
                     texel_size: float | None = None,
                     normal_strength: float = 2.5,
                     base_color: tuple[float, float, float] = (0.88, 0.86, 0.80)) -> MaterialMaps:
    f1, edge = worley_noise(size, 8, seed, tileable=tileable)
    glaze = fractal_noise(size, seed + 1, octaves=4, tileable=tileable)
    cracks = smoothstep(0.0, 0.05, edge)
    height = np.clip(0.7 * (1.0 - f1) + 0.3 * glaze, 0.0, 1.0)
    color = np.array(base_color, dtype=np.float64)
    albedo = np.clip(color[None, None, :] + (glaze - 0.5)[..., None] * 0.05, 0.0, 1.0)
    albedo *= (0.85 + 0.15 * cracks)[..., None]
    roughness = np.clip(0.18 + 0.10 * glaze + 0.15 * (1.0 - cracks), 0.0, 1.0)
    metallic = np.zeros_like(height)
    normals = normal_map(height, strength=normal_strength,
                         texel_size=texel_size, periodic=tileable)
    ao = ambient_occlusion_from_height(height, periodic=tileable)
    return MaterialMaps(albedo, normals, roughness, height,
                        np.zeros_like(height), np.zeros_like(height),
                        metallic=metallic, ambient_occlusion=ao)


def generate_leather(size: int = 256, seed: int = 42, tileable: bool = False,
                     texel_size: float | None = None,
                     normal_strength: float = 3.5,
                     base_color: tuple[float, float, float] = (0.35, 0.18, 0.10)) -> MaterialMaps:
    f1, edge = worley_noise(size, 16, seed, tileable=tileable)
    folds = fractal_noise(size, seed + 1, octaves=4, base_cells=4, tileable=tileable)
    pores = smoothstep(0.0, 0.15, f1)
    height = np.clip(0.5 * (1.0 - f1) + 0.3 * folds + 0.2 * pores, 0.0, 1.0)
    color = np.array(base_color, dtype=np.float64)
    albedo = np.clip(color[None, None, :] + (folds - 0.5)[..., None] * 0.10, 0.0, 1.0)
    roughness = np.clip(0.55 + 0.20 * folds + 0.10 * (1.0 - pores), 0.0, 1.0)
    metallic = np.zeros_like(height)
    normals = normal_map(height, strength=normal_strength,
                         texel_size=texel_size, periodic=tileable)
    ao = ambient_occlusion_from_height(height, periodic=tileable)
    return MaterialMaps(albedo, normals, roughness, height,
                        np.zeros_like(height), np.zeros_like(height),
                        metallic=metallic, ambient_occlusion=ao)


def generate_fabric(size: int = 256, seed: int = 42, tileable: bool = True,
                    texel_size: float | None = None,
                    normal_strength: float = 2.0,
                    weave_cells: int = 16,
                    base_color: tuple[float, float, float] = (0.30, 0.35, 0.45)) -> MaterialMaps:
    if weave_cells < 2:
        raise ValueError("weave_cells must be >= 2")
    yy, xx = np.meshgrid(
        np.linspace(0.0, np.pi * 2.0 * weave_cells, size, endpoint=False),
        np.linspace(0.0, np.pi * 2.0 * weave_cells, size, endpoint=False),
        indexing="ij",
    )
    warp = 0.5 + 0.5 * np.sin(xx)
    weft = 0.5 + 0.5 * np.sin(yy)
    weave = np.where((np.floor(xx / np.pi) + np.floor(yy / np.pi)) % 2 == 0, warp, weft)
    fiber = fractal_noise(size, seed, octaves=3, base_cells=weave_cells, tileable=tileable)
    height = np.clip(0.75 * weave + 0.25 * fiber, 0.0, 1.0)
    color = np.array(base_color, dtype=np.float64)
    albedo = np.clip(color[None, None, :] + (fiber - 0.5)[..., None] * 0.08, 0.0, 1.0)
    roughness = np.clip(0.85 - 0.10 * weave, 0.0, 1.0)
    metallic = np.zeros_like(height)
    normals = normal_map(height, strength=normal_strength,
                         texel_size=texel_size, periodic=tileable)
    ao = ambient_occlusion_from_height(height, periodic=tileable)
    return MaterialMaps(albedo, normals, roughness, height,
                        np.zeros_like(height), np.zeros_like(height),
                        metallic=metallic, ambient_occlusion=ao)


def generate_snow(size: int = 256, seed: int = 42, tileable: bool = False,
                  texel_size: float | None = None,
                  normal_strength: float = 2.0) -> MaterialMaps:
    drift = fractal_noise(size, seed, octaves=5, tileable=tileable)
    crust = fractal_noise(size, seed + 1, octaves=4, base_cells=10, tileable=tileable)
    height = np.clip(0.7 * drift + 0.3 * crust, 0.0, 1.0)
    albedo = _color_ramp(height, [
        (0.0, (0.62, 0.70, 0.80)),
        (0.5, (0.80, 0.86, 0.93)),
        (1.0, (0.94, 0.96, 0.99)),
    ])
    roughness = np.clip(0.45 + 0.25 * crust, 0.0, 1.0)
    metallic = np.zeros_like(height)
    normals = normal_map(height, strength=normal_strength,
                         texel_size=texel_size, periodic=tileable)
    ao = ambient_occlusion_from_height(height, periodic=tileable)
    return MaterialMaps(albedo, normals, roughness, height,
                        np.ones_like(height), np.zeros_like(height),
                        metallic=metallic, ambient_occlusion=ao)


def generate_moss(size: int = 256, seed: int = 42, tileable: bool = False,
                  texel_size: float | None = None,
                  normal_strength: float = 3.0) -> MaterialMaps:
    f1, edge = worley_noise(size, 12, seed, tileable=tileable)
    clump = fractal_noise(size, seed + 1, octaves=5, tileable=tileable)
    height = np.clip(0.6 * (1.0 - f1) + 0.4 * clump, 0.0, 1.0)
    albedo = _color_ramp(height, [
        (0.0, (0.10, 0.18, 0.08)),
        (0.5, (0.19, 0.31, 0.16)),
        (1.0, (0.32, 0.44, 0.22)),
    ])
    roughness = np.clip(0.80 + 0.15 * clump, 0.0, 1.0)
    metallic = np.zeros_like(height)
    normals = normal_map(height, strength=normal_strength,
                         texel_size=texel_size, periodic=tileable)
    ao = ambient_occlusion_from_height(height, periodic=tileable)
    return MaterialMaps(albedo, normals, roughness, height,
                        np.zeros_like(height), np.ones_like(height),
                        metallic=metallic, ambient_occlusion=ao)


FAMILIES: dict[str, MaterialFamily] = {
    "stone":   MaterialFamily("stone",   generate_stone,   {"normal_strength": 5.0}),
    "wood":    MaterialFamily("wood",    generate_wood,    {"normal_strength": 3.0}),
    "metal":   MaterialFamily("metal",   generate_metal,   {"normal_strength": 2.0}),
    "ceramic": MaterialFamily("ceramic", generate_ceramic, {"normal_strength": 2.5}),
    "leather": MaterialFamily("leather", generate_leather, {"normal_strength": 3.5}),
    "fabric":  MaterialFamily("fabric",  generate_fabric,  {"normal_strength": 2.0}),
    "snow":    MaterialFamily("snow",    generate_snow,    {"normal_strength": 2.0}),
    "moss":    MaterialFamily("moss",    generate_moss,    {"normal_strength": 3.0}),
}


def generate_family(name: str, size: int = 256, seed: int = 42,
                    tileable: bool = False,
                    texel_size: float | None = None,
                    **params) -> MaterialMaps:
    if name not in FAMILIES:
        raise ValueError(f"unknown family {name!r}; known: {sorted(FAMILIES)}")
    fam = FAMILIES[name]
    merged = dict(fam.default_params)
    merged.update(params)
    return fam.builder(size=size, seed=seed, tileable=tileable,
                       texel_size=texel_size, **merged)
