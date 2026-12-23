from __future__ import annotations
import numpy as np


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    """Hermite smoothstep. Raises if edge0 == edge1."""
    if edge0 == edge1:
        raise ValueError("smoothstep edges must differ")
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def surface_slope(height: np.ndarray, texel_size: float | None = None) -> np.ndarray:
    """Dimensionless slope magnitude sqrt(dx^2 + dy^2).

    Parameters
    ----------
    height : (H, W) array in [0, 1].
    texel_size : float or None
        Physical size of a texel in height-units per pixel. If None, the
        gradient is normalized by the image's own extent so that a ramp
        from 0 to 1 across the full image has slope 1 regardless of
        resolution. Pass an explicit texel_size to work in world units.

    Returns
    -------
    (H, W) array >= 0. For a unit ramp across the image, slope ~= 1.
    """
    if height.ndim != 2:
        raise ValueError("height must be 2D")
    h, w = height.shape
    if texel_size is None:
        # Normalize so per-pixel derivative is in image-width units.
        # np.gradient uses spacing 1 pixel; multiply by (n - 1) to get
        # change per image-extent. We use the smaller extent for square
        # outputs it's identical; for non-square we average.
        sx = float(w - 1) if w > 1 else 1.0
        sy = float(h - 1) if h > 1 else 1.0
        dy, dx = np.gradient(height)
        dx = dx * sx
        dy = dy * sy
    else:
        if texel_size <= 0:
            raise ValueError("texel_size must be positive")
        dy, dx = np.gradient(height, texel_size)
    return np.sqrt(dx * dx + dy * dy)


def snow_mask(height: np.ndarray, coverage: float = 0.70,
              softness: float = 0.08, slope_limit: float = 0.30,
              texel_size: float | None = None) -> np.ndarray:
    """Height-driven snow coverage with slope gating.

    coverage in [0, 1]: 0 -> no snow, 1 -> snow everywhere.
    softness > 0: transition width around the height threshold.
    slope_limit in (0, 1): slopes above `slope_limit` lose snow; the gate
    falls off to 0 by 2*slope_limit.
    """
    if not 0.0 <= coverage <= 1.0 or softness <= 0.0:
        raise ValueError("coverage must be [0,1] and softness must be positive")
    if not 0.0 < slope_limit < 1.0:
        raise ValueError("slope_limit must be in (0, 1)")

    # coverage = 1 -> threshold 0 -> snow everywhere (height_gate ~ 1 for h>0)
    # coverage = 0 -> threshold 1 -> height_gate = 0 unless height == 1
    threshold = 1.0 - coverage
    if coverage == 0.0:
        height_gate = np.zeros_like(height)
    elif coverage == 1.0:
        height_gate = np.ones_like(height)
    else:
        height_gate = smoothstep(threshold - softness, threshold + softness, height)

    slope = surface_slope(height, texel_size=texel_size)
    slope_gate = 1.0 - smoothstep(slope_limit, slope_limit * 2.0 + 1e-9, slope)
    return np.clip(height_gate * (0.35 + 0.65 * slope_gate), 0.0, 1.0)


def moss_mask(height: np.ndarray, seed_noise: np.ndarray,
              density: float = 0.42, slope_tolerance: float = 0.55,
              texel_size: float | None = None) -> np.ndarray:
    """Moss distribution: noise-driven, slope-gated, biased to low height.

    density in [0, 1]: 0 -> no moss, 1 -> moss everywhere noise allows.
    slope_tolerance in (0, 1): moss prefers slopes below this value.
    moisture_proxy biases moss toward lower heights (crevices).
    """
    if not 0.0 <= density <= 1.0:
        raise ValueError("density must be in [0,1]")
    if not 0.0 < slope_tolerance < 1.0:
        raise ValueError("slope_tolerance must be in (0, 1)")

    slope = surface_slope(height, texel_size=texel_size)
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
               texel_size: float | None = None) -> np.ndarray:
    """Tangent-space normal map encoded in [0, 1].

    strength : dimensionless multiplier. Resolution-independent because
        gradients are normalized to image-extent units when texel_size is None.
    green channel: -dy (OpenGL convention: +Y up). Flip if your renderer
    expects DirectX (+Y down).
    """
    if strength <= 0:
        raise ValueError("strength must be positive")
    if height.ndim != 2:
        raise ValueError("height must be 2D")
    h, w = height.shape
    if texel_size is None:
        sx = float(w - 1) if w > 1 else 1.0
        sy = float(h - 1) if h > 1 else 1.0
        dy, dx = np.gradient(height)
        dx = dx * sx
        dy = dy * sy
    else:
        if texel_size <= 0:
            raise ValueError("texel_size must be positive")
        dy, dx = np.gradient(height, texel_size)

    nx = -dx * strength
    ny = -dy * strength
    nz = np.ones_like(height)
    length = np.sqrt(nx * nx + ny * ny + nz * nz)
    vectors = np.stack((nx / length, ny / length, nz / length), axis=-1)
    return np.clip(vectors * 0.5 + 0.5, 0.0, 1.0)


def blend(base: np.ndarray, layer: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Linear blend. Works for 2D (scalar) and 3D (RGB) base/layer."""
    m = mask[..., None] if base.ndim == 3 else mask
    return np.clip(base * (1.0 - m) + layer * m, 0.0, 1.0)
