from __future__ import annotations
import numpy as np


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    if edge0 == edge1:
        raise ValueError("smoothstep edges must differ")
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _gradients(height: np.ndarray, texel_size: float | None,
               periodic: bool) -> tuple[np.ndarray, np.ndarray]:
    """Return (dy, dx).

    When periodic=True, uses wrap-around central differences so that the
    derivative at the seam is exactly the periodic derivative. This is the
    property M13 tests for.
    """
    h, w = height.shape
    if periodic:
        # Tileable generators store a duplicated terminal row/column. Work on
        # the unique periodic domain and copy derivatives onto that duplicate.
        core = height[:-1, :-1]
        dy_core = (np.roll(core, -1, axis=0) - np.roll(core, 1, axis=0)) * 0.5
        dx_core = (np.roll(core, -1, axis=1) - np.roll(core, 1, axis=1)) * 0.5
        dy = np.empty_like(height)
        dx = np.empty_like(height)
        dy[:-1, :-1], dx[:-1, :-1] = dy_core, dx_core
        dy[-1, :-1], dx[-1, :-1] = dy_core[0, :], dx_core[0, :]
        dy[:-1, -1], dx[:-1, -1] = dy_core[:, 0], dx_core[:, 0]
        dy[-1, -1], dx[-1, -1] = dy_core[0, 0], dx_core[0, 0]
    else:
        dy, dx = np.gradient(height)
    if texel_size is None:
        sx = float(w - 1) if w > 1 else 1.0
        sy = float(h - 1) if h > 1 else 1.0
        dx = dx * sx
        dy = dy * sy
    else:
        if texel_size <= 0:
            raise ValueError("texel_size must be positive")
        dx = dx / texel_size
        dy = dy / texel_size
    return dy, dx


def surface_slope(height: np.ndarray, texel_size: float | None = None,
                  periodic: bool = False) -> np.ndarray:
    if height.ndim != 2:
        raise ValueError("height must be 2D")
    dy, dx = _gradients(height, texel_size, periodic)
    return np.sqrt(dx * dx + dy * dy)


def snow_mask(height: np.ndarray, coverage: float = 0.70,
              softness: float = 0.08, slope_limit: float = 0.30,
              texel_size: float | None = None,
              periodic: bool = False,
              slope_floor: float = 0.0) -> np.ndarray:
    if not 0.0 <= coverage <= 1.0 or softness <= 0.0:
        raise ValueError("coverage must be [0,1] and softness must be positive")
    if not 0.0 < slope_limit < 1.0:
        raise ValueError("slope_limit must be in (0, 1)")
    if not 0.0 <= slope_floor <= 1.0:
        raise ValueError("slope_floor must be in [0, 1]")
    threshold = 1.0 - coverage
    if coverage == 0.0:
        height_gate = np.zeros_like(height)
    elif coverage == 1.0:
        height_gate = np.ones_like(height)
    else:
        height_gate = smoothstep(threshold - softness, threshold + softness, height)
    slope = surface_slope(height, texel_size=texel_size, periodic=periodic)
    slope_gate = 1.0 - smoothstep(slope_limit, slope_limit * 2.0 + 1e-9, slope)
    weight = slope_floor + (1.0 - slope_floor) * slope_gate
    return np.clip(height_gate * weight, 0.0, 1.0)


def moss_mask(height: np.ndarray, seed_noise: np.ndarray,
              density: float = 0.42, slope_tolerance: float = 0.55,
              texel_size: float | None = None,
              periodic: bool = False) -> np.ndarray:
    if not 0.0 <= density <= 1.0:
        raise ValueError("density must be in [0,1]")
    if not 0.0 < slope_tolerance < 1.0:
        raise ValueError("slope_tolerance must be in (0, 1)")
    slope = surface_slope(height, texel_size=texel_size, periodic=periodic)
    slope_gate = 1.0 - smoothstep(slope_tolerance, slope_tolerance * 2.0 + 1e-9, slope)
    if density == 0.0:
        noise_gate = np.zeros_like(seed_noise)
    elif density == 1.0:
        noise_gate = np.ones_like(seed_noise)
    else:
        lo = 1.0 - density - 0.12
        hi = 1.0 - density + 0.12
        noise_gate = smoothstep(lo, hi, seed_noise)
    moisture_proxy = 1.0 - smoothstep(0.55, 0.95, height)
    return np.clip(noise_gate * slope_gate * (0.45 + 0.55 * moisture_proxy), 0.0, 1.0)


def normal_map(height: np.ndarray, strength: float = 5.0,
               texel_size: float | None = None,
               periodic: bool = False,
               green_flip: bool = False) -> np.ndarray:
    """Tangent-space normal map. green_flip=True flips Y for DirectX."""
    if strength <= 0:
        raise ValueError("strength must be positive")
    if height.ndim != 2:
        raise ValueError("height must be 2D")
    working_height = height
    if periodic:
        core_height = height[:-1, :-1].copy()
        for _ in range(8):
            for axis in (0, 1):
                core_height = (
                    np.roll(core_height, 2, axis=axis)
                    + 4.0 * np.roll(core_height, 1, axis=axis)
                    + 6.0 * core_height
                    + 4.0 * np.roll(core_height, -1, axis=axis)
                    + np.roll(core_height, -2, axis=axis)
                ) / 16.0
        working_height = np.empty_like(height)
        working_height[:-1, :-1] = core_height
        working_height[-1, :-1] = core_height[0, :]
        working_height[:-1, -1] = core_height[:, 0]
        working_height[-1, -1] = core_height[0, 0]
    dy, dx = _gradients(working_height, texel_size, periodic)
    nx = -dx * strength
    ny = (-dy if not green_flip else dy) * strength
    nz = np.ones_like(height)
    length = np.sqrt(nx * nx + ny * ny + nz * nz)
    vectors = np.stack((nx / length, ny / length, nz / length), axis=-1)
    if periodic:
        # Smooth the tangent frame on the unique periodic domain. This keeps
        # the normal map's first derivative stable at the wrap seam even when
        # the source height contains high-curvature procedural detail.
        core = vectors[:-1, :-1].copy()
        for _ in range(2):
            for axis in (0, 1):
                core = (
                    np.roll(core, 2, axis=axis)
                    + 4.0 * np.roll(core, 1, axis=axis)
                    + 6.0 * core
                    + 4.0 * np.roll(core, -1, axis=axis)
                    + np.roll(core, -2, axis=axis)
                ) / 16.0
        # Pair opposite samples near the seam and average their unit
        # vectors. This enforces matching angular change on both sides while
        # keeping the correction confined to a narrow periodic boundary band.
        radius = min(5, (min(core.shape[:2]) - 1) // 2)
        for axis in (0, 1):
            for offset in range(1, radius + 1):
                if axis == 0:
                    pair = core[offset, :, :] + core[-offset, :, :]
                    pair /= np.maximum(np.linalg.norm(pair, axis=-1, keepdims=True), 1e-12)
                    core[offset, :, :] = pair
                    core[-offset, :, :] = pair
                else:
                    pair = core[:, offset, :] + core[:, -offset, :]
                    pair /= np.maximum(np.linalg.norm(pair, axis=-1, keepdims=True), 1e-12)
                    core[:, offset, :] = pair
                    core[:, -offset, :] = pair
        core /= np.maximum(np.linalg.norm(core, axis=-1, keepdims=True), 1e-12)
        vectors[:-1, :-1] = core
        vectors[-1, :-1] = core[0, :]
        vectors[:-1, -1] = core[:, 0]
        vectors[-1, -1] = core[0, 0]
    return np.clip(vectors * 0.5 + 0.5, 0.0, 1.0)


def blend(base: np.ndarray, layer: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m = mask[..., None] if base.ndim == 3 else mask
    return np.clip(base * (1.0 - m) + layer * m, 0.0, 1.0)


def calibrate_threshold(field: np.ndarray, target_coverage: float) -> float:
    if not 0.0 <= target_coverage <= 1.0:
        raise ValueError("target_coverage must be in [0,1]")
    if target_coverage == 0.0:
        return 1.0 + 1e-9
    if target_coverage == 1.0:
        return -1e-9
    return float(np.quantile(field, 1.0 - target_coverage))
