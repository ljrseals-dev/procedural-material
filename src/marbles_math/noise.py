from __future__ import annotations
import numpy as np


def _fade(t: np.ndarray) -> np.ndarray:
    """Quintic fade curve. Maps [0,1] -> [0,1], C2 continuous at endpoints."""
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def value_noise(size: int, cells: int, rng: np.random.Generator,
                tileable: bool = False) -> np.ndarray:
    """Deterministic 2D value noise on a `cells x cells` lattice.

    Parameters
    ----------
    size : int >= 2
    cells : int >= 1
    rng : np.random.Generator
    tileable : bool
        If True, the lattice is periodic and the output wraps in x and y.
        If False (default), lattice is (cells+1)x(cells+1) and the domain
        is open at the top edge (endpoint sampled exactly).

    Returns
    -------
    (size, size) float64 in [0, 1].
    """
    if size < 2 or cells < 1:
        raise ValueError("size must be >= 2 and cells must be >= 1")

    coords = np.linspace(0.0, float(cells), size, endpoint=True)
    gx, gy = np.meshgrid(coords, coords, indexing="xy")

    if tileable:
        # Periodic lattice: store `cells` rows/cols, index modulo cells.
        lattice = rng.random((cells, cells), dtype=np.float64)
        # Domain [0, cells) with periodic wrap; shift by one period so the
        # final sample lands at cells-eps instead of duplicating cell 0.
        gx = np.mod(gx, float(cells))
        gy = np.mod(gy, float(cells))
        ix = np.floor(gx).astype(np.int64) % cells
        iy = np.floor(gy).astype(np.int64) % cells
        ix1 = (ix + 1) % cells
        iy1 = (iy + 1) % cells
        fx = _fade(gx - np.floor(gx))
        fy = _fade(gy - np.floor(gy))
        a = lattice[iy, ix]
        b = lattice[iy, ix1]
        c = lattice[iy1, ix]
        d = lattice[iy1, ix1]
    else:
        lattice = rng.random((cells + 1, cells + 1), dtype=np.float64)
        ix = np.minimum(gx.astype(np.int64), cells - 1)
        iy = np.minimum(gy.astype(np.int64), cells - 1)
        fx = _fade(gx - ix)
        fy = _fade(gy - iy)
        a = lattice[iy, ix]
        b = lattice[iy, ix + 1]
        c = lattice[iy + 1, ix]
        d = lattice[iy + 1, ix + 1]

    top = a * (1.0 - fx) + b * fx
    bottom = c * (1.0 - fx) + d * fx
    return bottom * (1.0 - fy) + top * fy


def fractal_noise(size: int, seed: int, octaves: int = 5,
                  persistence: float = 0.52, base_cells: int = 3,
                  tileable: bool = False) -> np.ndarray:
    """Normalized fractal value noise (fBm) in [0, 1].

    Each octave doubles the lattice frequency. `persistence` in (0, 1) controls
    amplitude decay. Output is min-max normalized per call; if the underlying
    field is constant the function returns zeros.
    """
    if octaves < 1 or not 0.0 < persistence < 1.0:
        raise ValueError("octaves must be positive and persistence in (0, 1)")
    if base_cells < 1:
        raise ValueError("base_cells must be >= 1")

    rng = np.random.default_rng(seed)
    total = np.zeros((size, size), dtype=np.float64)
    amplitude, amplitude_sum = 1.0, 0.0
    for octave in range(octaves):
        layer = value_noise(size, base_cells * (2 ** octave), rng,
                            tileable=tileable)
        total += layer * amplitude
        amplitude_sum += amplitude
        amplitude *= persistence
    result = total / amplitude_sum
    lo, hi = float(result.min()), float(result.max())
    return (result - lo) / (hi - lo) if hi > lo else np.zeros_like(result)
