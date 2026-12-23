from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import numpy as np
from .noise import fractal_noise, worley_noise, periodic_1d_streak
from .effects import smoothstep, normal_map, blend, snow_mask, moss_mask
from .generator import MaterialMaps, ambient_occlusion_from_height


@dataclass(frozen=True)
class MaterialFamily:
    name: str
    builder: Callable[..., MaterialMaps]
    default_params: dict


def _color_ramp(t: np.ndarray, stops: list[tuple[float, tuple[float, float, float]]]) -> np.ndarray:
    ts = np.array([s[0] for s in stops], dtype=np.float64)
    cs = np.array([s[1] for s in stops], dtype=np.float64)
    out = np.zeros(t.shape + (3,), dtype=np.float64)
    for i in range(3):
        out[..., i] = np.interp(t, ts, cs[:, i])
    return np.clip(out, 0.0, 1.0)


def _finish(albedo, height, roughness, metallic, snow, moss,
            normal_strength, tileable, texel_size, green_flip=False):
    normals = normal_map(height, strength=normal_strength,
                         texel_size=texel_size, periodic=tileable,
                         green_flip=green_flip)
    ao = ambient_occlusion_from_height(height, periodic=tileable)
    return MaterialMaps(albedo, normals, roughness, height, snow, moss,
                        metallic=metallic, ambient_occlusion=ao)


def generate_stone(size=256, seed=42, tileable=False, texel_size=None,
                   normal_strength=5.0, snow_coverage=0.0, moss_density=0.0,
                   green_flip=False):
    base = fractal_noise(size, seed, octaves=5, tileable=tileable)
    detail = fractal_noise(size, seed + 1, octaves=4, base_cells=7, tileable=tileable)
    f1, edge = worley_noise(size, 6, seed + 2, tileable=tileable)
    cracks = smoothstep(0.0, 0.08, edge)
    height = np.clip(0.65 * base + 0.20 * detail + 0.15 * (1.0 - f1) * cracks, 0.0, 1.0)
    stone = np.array([0.43, 0.34, 0.27])
    albedo = np.clip(stone[None, None, :] + ((detail - 0.5) * 0.14)[..., None], 0.0, 1.0)
    albedo *= (0.85 + 0.15 * cracks)[..., None]
    if moss_density > 0.0:
        moss = moss_mask(height, detail, density=moss_density,
                         texel_size=texel_size, periodic=tileable)
        albedo = blend(albedo, np.broadcast_to(np.array([0.19, 0.31, 0.16]), albedo.shape), moss)
    else:
        moss = np.zeros_like(height)
    if snow_coverage > 0.0:
        snow = snow_mask(height, coverage=snow_coverage,
                         texel_size=texel_size, periodic=tileable)
        albedo = blend(albedo, np.broadcast_to(np.array([0.83, 0.88, 0.94]), albedo.shape), snow)
    else:
        snow = np.zeros_like(height)
    roughness = np.clip(0.82 - 0.22 * moss + 0.08 * snow, 0.0, 1.0)
    return _finish(albedo, height, roughness, np.zeros_like(height),
                   snow, moss, normal_strength, tileable, texel_size, green_flip)


def generate_wood(size=256, seed=42, tileable=False, texel_size=None,
                  normal_strength=3.0, plank_count=4, green_flip=False):
    if plank_count < 1:
        raise ValueError("plank_count must be >= 1")
    grain = fractal_noise(size, seed, octaves=4, base_cells=2, tileable=tileable)
    fiber = fractal_noise(size, seed + 1, octaves=5, base_cells=12, tileable=tileable)
    yy = np.linspace(0.0, float(plank_count) * 2.0 * np.pi, size, endpoint=tileable)
    rings = 0.5 + 0.5 * np.sin(yy[:, None] + 4.0 * grain)
    height = np.clip(0.6 * rings + 0.3 * fiber + 0.1 * grain, 0.0, 1.0)
    albedo = _color_ramp(height, [
        (0.0, (0.18, 0.10, 0.05)),
        (0.5, (0.42, 0.26, 0.14)),
        (1.0, (0.62, 0.42, 0.24)),
    ])
    roughness = np.clip(0.72 + 0.15 * fiber, 0.0, 1.0)
    return _finish(albedo, height, roughness, np.zeros_like(height),
                   np.zeros_like(height), np.zeros_like(height),
                   normal_strength, tileable, texel_size, green_flip)


def generate_metal(size=256, seed=42, tileable=False, texel_size=None,
                   normal_strength=2.0,
                   base_color=(0.72, 0.74, 0.78),
                   metallic=1.0, green_flip=False):
    """Brushed metal. Brush fields are 1D-periodic in their varying axis.

    M11 fix: when tileable=True, brush streaks wrap exactly in x (and are
    constant in y), and micro-noise is periodic. Verified by
    test_metal_tileable_all_maps.
    """
    if not 0.0 <= metallic <= 1.0:
        raise ValueError("metallic must be in [0,1]")
    # Brush along x: 1D periodic streaks varying in x, constant in y.
    brush_x = periodic_1d_streak(size, seed, axis=1)      # (size, size), varies along x
    # Secondary noise: perpendicular streaks varying in y.
    brush_y = periodic_1d_streak(size, seed + 1, axis=0)  # varies along y
    micro = fractal_noise(size, seed + 3, octaves=3, base_cells=16, tileable=tileable)
    # Combine: height is periodic in both axes when tileable=True because
    # brush_x is periodic in x and constant in y, brush_y periodic in y and
    # constant in x, and micro is periodic in both.
    height = np.clip(0.55 * brush_x + 0.25 * brush_y + 0.20 * micro, 0.0, 1.0)
    color = np.array(base_color, dtype=np.float64)
    albedo = np.clip(color[None, None, :] + (micro - 0.5)[..., None] * 0.08, 0.0, 1.0)
    roughness = np.clip(0.25 + 0.15 * micro, 0.0, 1.0)
    met = np.full_like(height, metallic)
    return _finish(albedo, height, roughness, met,
                   np.zeros_like(height), np.zeros_like(height),
                   normal_strength, tileable, texel_size, green_flip)


def generate_ceramic(size=256, seed=42, tileable=False, texel_size=None,
                     normal_strength=2.5,
                     base_color=(0.88, 0.86, 0.80), green_flip=False):
    f1, edge = worley_noise(size, 8, seed, tileable=tileable)
    glaze = fractal_noise(size, seed + 1, octaves=4, tileable=tileable)
    cracks = smoothstep(0.0, 0.05, edge)
    height = np.clip(0.7 * (1.0 - f1) + 0.3 * glaze, 0.0, 1.0)
    color = np.array(base_color, dtype=np.float64)
    albedo = np.clip(color[None, None, :] + (glaze - 0.5)[..., None] * 0.05, 0.0, 1.0)
    albedo *= (0.85 + 0.15 * cracks)[..., None]
    roughness = np.clip(0.18 + 0.10 * glaze + 0.15 * (1.0 - cracks), 0.0, 1.0)
    return _finish(albedo, height, roughness, np.zeros_like(height),
                   np.zeros_like(height), np.zeros_like(height),
                   normal_strength, tileable, texel_size, green_flip)


def generate_leather(size=256, seed=42, tileable=False, texel_size=None,
                     normal_strength=3.5,
                     base_color=(0.35, 0.18, 0.10), green_flip=False):
    f1, _ = worley_noise(size, 16, seed, tileable=tileable)
    folds = fractal_noise(size, seed + 1, octaves=4, base_cells=4, tileable=tileable)
    pores = smoothstep(0.0, 0.15, f1)
    height = np.clip(0.5 * (1.0 - f1) + 0.3 * folds + 0.2 * pores, 0.0, 1.0)
    color = np.array(base_color, dtype=np.float64)
    albedo = np.clip(color[None, None, :] + (folds - 0.5)[..., None] * 0.10, 0.0, 1.0)
    roughness = np.clip(0.55 + 0.20 * folds + 0.10 * (1.0 - pores), 0.0, 1.0)
    return _finish(albedo, height, roughness, np.zeros_like(height),
                   np.zeros_like(height), np.zeros_like(height),
                   normal_strength, tileable, texel_size, green_flip)


def generate_fabric(size=256, seed=42, tileable=True, texel_size=None,
                    normal_strength=2.0, weave_cells=16,
                    base_color=(0.30, 0.35, 0.45), green_flip=False):
    if weave_cells < 2:
        raise ValueError("weave_cells must be >= 2")
    yy, xx = np.meshgrid(
        np.linspace(0.0, np.pi * 2.0 * weave_cells, size, endpoint=tileable),
        np.linspace(0.0, np.pi * 2.0 * weave_cells, size, endpoint=tileable),
        indexing="ij",
    )
    warp = 0.5 + 0.5 * np.sin(xx)
    weft = 0.5 + 0.5 * np.sin(yy)
    checker = 0.5 + 0.5 * np.cos(xx) * np.cos(yy)
    weave = checker * warp + (1.0 - checker) * weft
    fiber = fractal_noise(size, seed, octaves=3, base_cells=weave_cells, tileable=tileable)
    height = np.clip(0.75 * weave + 0.25 * fiber, 0.0, 1.0)
    color = np.array(base_color, dtype=np.float64)
    albedo = np.clip(color[None, None, :] + (fiber - 0.5)[..., None] * 0.08, 0.0, 1.0)
    roughness = np.clip(0.85 - 0.10 * weave, 0.0, 1.0)
    return _finish(albedo, height, roughness, np.zeros_like(height),
                   np.zeros_like(height), np.zeros_like(height),
                   normal_strength, tileable, texel_size, green_flip)


def generate_snow(size=256, seed=42, tileable=False, texel_size=None,
                  normal_strength=2.0, green_flip=False):
    drift = fractal_noise(size, seed, octaves=5, tileable=tileable)
    crust = fractal_noise(size, seed + 1, octaves=4, base_cells=10, tileable=tileable)
    height = np.clip(0.7 * drift + 0.3 * crust, 0.0, 1.0)
    albedo = _color_ramp(height, [
        (0.0, (0.62, 0.70, 0.80)),
        (0.5, (0.80, 0.86, 0.93)),
        (1.0, (0.94, 0.96, 0.99)),
    ])
    roughness = np.clip(0.45 + 0.25 * crust, 0.0, 1.0)
    return _finish(albedo, height, roughness, np.zeros_like(height),
                   np.ones_like(height), np.zeros_like(height),
                   normal_strength, tileable, texel_size, green_flip)


def generate_moss(size=256, seed=42, tileable=False, texel_size=None,
                  normal_strength=3.0, green_flip=False):
    f1, _ = worley_noise(size, 12, seed, tileable=tileable)
    clump = fractal_noise(size, seed + 1, octaves=5, tileable=tileable)
    height = np.clip(0.6 * (1.0 - f1) + 0.4 * clump, 0.0, 1.0)
    albedo = _color_ramp(height, [
        (0.0, (0.10, 0.18, 0.08)),
        (0.5, (0.19, 0.31, 0.16)),
        (1.0, (0.32, 0.44, 0.22)),
    ])
    roughness = np.clip(0.80 + 0.15 * clump, 0.0, 1.0)
    return _finish(albedo, height, roughness, np.zeros_like(height),
                   np.zeros_like(height), np.ones_like(height),
                   normal_strength, tileable, texel_size, green_flip)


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
