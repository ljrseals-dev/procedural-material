from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .noise import fractal_noise
from .effects import snow_mask, moss_mask, normal_map, blend


@dataclass(frozen=True)
class MaterialMaps:
    albedo: np.ndarray
    normal: np.ndarray
    roughness: np.ndarray
    height: np.ndarray
    snow: np.ndarray
    moss: np.ndarray


def generate_material(size: int = 256, seed: int = 42,
                      snow_coverage: float = 0.70,
                      snow_opacity: float = 0.21,
                      moss_density: float = 0.38,
                      normal_strength: float = 5.0,
                      tileable: bool = False,
                      texel_size: float | None = None) -> MaterialMaps:
    """Generate a complete procedural PBR material.

    Parameters
    ----------
    size : int >= 16
    seed : int
    snow_coverage : float in [0, 1]
    snow_opacity : float in [0, 1]
        Controls how opaque snow is in albedo: mask is scaled by
        (0.65 + snow_opacity). At 0.0, snow is still partially opaque
        (0.65); pass 0.0 with snow_coverage=0 for no snow at all.
    moss_density : float in [0, 1]
    normal_strength : float > 0, dimensionless.
    tileable : bool
        If True, height and detail fields wrap in x and y.
    texel_size : float or None
        Passed through to effects; None = image-extent normalization.
    """
    if size < 16:
        raise ValueError("size must be at least 16")
    if not 0.0 <= snow_coverage <= 1.0:
        raise ValueError("snow_coverage must be in [0, 1]")
    if not 0.0 <= snow_opacity <= 1.0:
        raise ValueError("snow_opacity must be in [0, 1]")
    if not 0.0 <= moss_density <= 1.0:
        raise ValueError("moss_density must be in [0, 1]")
    if normal_strength <= 0.0:
        raise ValueError("normal_strength must be positive")

    height = fractal_noise(size, seed, octaves=5, tileable=tileable)
    detail = fractal_noise(size, seed + 1, octaves=4, base_cells=7,
                           tileable=tileable)
    height = np.clip(0.78 * height + 0.22 * detail, 0.0, 1.0)

    snow = snow_mask(height, coverage=snow_coverage, texel_size=texel_size)
    moss = moss_mask(height, detail, density=moss_density, texel_size=texel_size)

    stone = np.array([0.43, 0.34, 0.27], dtype=np.float64)
    snow_color = np.array([0.83, 0.88, 0.94], dtype=np.float64)
    moss_color = np.array([0.19, 0.31, 0.16], dtype=np.float64)

    variation = (detail - 0.5) * 0.12
    base = np.clip(stone[None, None, :] + variation[..., None], 0.0, 1.0)

    albedo = blend(base, np.broadcast_to(moss_color, base.shape), moss)
    snow_alpha = np.clip(snow * (0.65 + snow_opacity), 0.0, 1.0)
    albedo = blend(albedo, np.broadcast_to(snow_color, base.shape), snow_alpha)

    roughness = np.clip(0.82 - 0.22 * moss + 0.08 * snow, 0.0, 1.0)
    normals = normal_map(height, strength=normal_strength, texel_size=texel_size)
    return MaterialMaps(albedo, normals, roughness, height, snow, moss)
