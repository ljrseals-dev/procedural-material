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
    metallic: np.ndarray | None = None
    ambient_occlusion: np.ndarray | None = None

    def all_fields(self) -> dict[str, np.ndarray]:
        out = {
            "albedo": self.albedo, "normal": self.normal,
            "roughness": self.roughness, "height": self.height,
            "snow": self.snow, "moss": self.moss,
        }
        if self.metallic is not None:
            out["metallic"] = self.metallic
        if self.ambient_occlusion is not None:
            out["ambient_occlusion"] = self.ambient_occlusion
        return out


def ambient_occlusion_from_height(height: np.ndarray, radius: int = 4,
                                  strength: float = 1.5,
                                  periodic: bool = False) -> np.ndarray:
    if radius < 1:
        raise ValueError("radius must be >= 1")
    if strength <= 0:
        raise ValueError("strength must be positive")
    h, w = height.shape
    if periodic:
        core = height[:-1, :-1]
        acc = np.zeros_like(core)
        count = 0
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if dy == 0 and dx == 0:
                    continue
                shifted = np.roll(np.roll(core, dy, axis=0), dx, axis=1)
                acc += np.clip(shifted - core, 0.0, 1.0)
                count += 1
        core_ao = np.clip(1.0 - strength * (acc / count), 0.0, 1.0)
        # The neighborhood maximum creates small derivative kinks. Smooth
        # AO on the unique wrapped domain before restoring duplicate edges.
        for _ in range(4):
            for axis in (0, 1):
                core_ao = (
                    np.roll(core_ao, 2, axis=axis)
                    + 4.0 * np.roll(core_ao, 1, axis=axis)
                    + 6.0 * core_ao
                    + 4.0 * np.roll(core_ao, -1, axis=axis)
                    + np.roll(core_ao, -2, axis=axis)
                ) / 16.0
        ao = np.empty_like(height)
        ao[:-1, :-1] = core_ao
        ao[-1, :-1] = core_ao[0, :]
        ao[:-1, -1] = core_ao[:, 0]
        ao[-1, -1] = core_ao[0, 0]
        return ao
    acc = np.zeros_like(height)
    count = 0
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            ys = np.clip(np.arange(h) + dy, 0, h - 1)
            xs = np.clip(np.arange(w) + dx, 0, w - 1)
            shifted = height[np.ix_(ys, xs)]
            acc += np.clip(shifted - height, 0.0, 1.0)
            count += 1
    return np.clip(1.0 - strength * (acc / count), 0.0, 1.0)


def generate_material(size: int = 256, seed: int = 42,
                      snow_coverage: float = 0.70,
                      snow_opacity: float = 0.21,
                      moss_density: float = 0.38,
                      normal_strength: float = 5.0,
                      tileable: bool = False,
                      texel_size: float | None = None,
                      slope_floor: float = 0.0) -> MaterialMaps:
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
    detail = fractal_noise(size, seed + 1, octaves=4, base_cells=7, tileable=tileable)
    height = np.clip(0.78 * height + 0.22 * detail, 0.0, 1.0)
    snow = snow_mask(height, coverage=snow_coverage, texel_size=texel_size,
                     periodic=tileable, slope_floor=slope_floor)
    moss = moss_mask(height, detail, density=moss_density, texel_size=texel_size,
                     periodic=tileable)

    stone = np.array([0.43, 0.34, 0.27], dtype=np.float64)
    snow_color = np.array([0.83, 0.88, 0.94], dtype=np.float64)
    moss_color = np.array([0.19, 0.31, 0.16], dtype=np.float64)
    variation = (detail - 0.5) * 0.12
    base = np.clip(stone[None, None, :] + variation[..., None], 0.0, 1.0)

    albedo = blend(base, np.broadcast_to(moss_color, base.shape), moss)
    snow_alpha = np.clip(snow * (0.65 + snow_opacity), 0.0, 1.0)
    albedo = blend(albedo, np.broadcast_to(snow_color, base.shape), snow_alpha)

    roughness = np.clip(0.82 - 0.22 * moss + 0.08 * snow, 0.0, 1.0)
    normals = normal_map(height, strength=normal_strength,
                         texel_size=texel_size, periodic=tileable)
    metallic = np.zeros_like(height)
    ao = ambient_occlusion_from_height(height, periodic=tileable)
    return MaterialMaps(albedo, normals, roughness, height, snow, moss,
                        metallic=metallic, ambient_occlusion=ao)
