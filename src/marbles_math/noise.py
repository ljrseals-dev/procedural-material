from __future__ import annotations
import numpy as np


def _fade(t: np.ndarray) -> np.ndarray:
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def value_noise(size: int, cells: int, rng: np.random.Generator,
                tileable: bool = False) -> np.ndarray:
    if size < 2 or cells < 1:
        raise ValueError("size must be >= 2 and cells must be >= 1")
    coords = np.linspace(0.0, float(cells), size, endpoint=True)
    gx, gy = np.meshgrid(coords, coords, indexing="xy")
    if tileable:
        lattice = rng.random((cells, cells), dtype=np.float64)
        gx = np.mod(gx, float(cells)); gy = np.mod(gy, float(cells))
        ix = np.floor(gx).astype(np.int64) % cells
        iy = np.floor(gy).astype(np.int64) % cells
        ix1 = (ix + 1) % cells; iy1 = (iy + 1) % cells
        fx = _fade(gx - np.floor(gx)); fy = _fade(gy - np.floor(gy))
        a = lattice[iy, ix]; b = lattice[iy, ix1]
        c = lattice[iy1, ix]; d = lattice[iy1, ix1]
    else:
        lattice = rng.random((cells + 1, cells + 1), dtype=np.float64)
        ix = np.minimum(gx.astype(np.int64), cells - 1)
        iy = np.minimum(gy.astype(np.int64), cells - 1)
        fx = _fade(gx - ix); fy = _fade(gy - iy)
        a = lattice[iy, ix]; b = lattice[iy, ix + 1]
        c = lattice[iy + 1, ix]; d = lattice[iy + 1, ix + 1]
    top = a * (1.0 - fx) + b * fx
    bottom = c * (1.0 - fx) + d * fx
    return top * (1.0 - fy) + bottom * fy


def fractal_noise(size: int, seed: int, octaves: int = 5,
                  persistence: float = 0.52, base_cells: int = 3,
                  tileable: bool = False) -> np.ndarray:
    if size < 2 or octaves < 1 or not 0.0 < persistence < 1.0:
        raise ValueError("size must be >= 2, octaves positive, and persistence in (0, 1)")
    if base_cells < 1:
        raise ValueError("base_cells must be >= 1")
    # Avoid aliasing frequencies that cannot be represented by the requested
    # resolution. Keep at least one octave and preserve deterministic seed use.
    max_cells = max(1, size // 8)
    effective_base = min(base_cells, max_cells)
    rng = np.random.default_rng(seed)
    total = np.zeros((size, size), dtype=np.float64)
    amplitude, amplitude_sum = 1.0, 0.0
    for octave in range(octaves):
        cells = effective_base * (2 ** octave)
        if cells > max_cells:
            break
        layer = value_noise(size, cells, rng, tileable=tileable)
        total += layer * amplitude
        amplitude_sum += amplitude
        amplitude *= persistence
    result = total / amplitude_sum if amplitude_sum else total
    lo, hi = float(result.min()), float(result.max())
    return (result - lo) / (hi - lo) if hi > lo else np.zeros_like(result)


def worley_noise(size: int, cells: int, seed: int,
                 tileable: bool = True) -> tuple[np.ndarray, np.ndarray]:
    if size < 2 or cells < 1:
        raise ValueError("size must be >= 2 and cells must be >= 1")
    rng = np.random.default_rng(seed)
    pts_y = rng.random((cells, cells), dtype=np.float64)
    pts_x = rng.random((cells, cells), dtype=np.float64)
    coords = np.linspace(0.0, float(cells), size, endpoint=tileable)
    gx, gy = np.meshgrid(coords, coords, indexing="xy")
    cx = np.floor(gx).astype(np.int64)
    cy = np.floor(gy).astype(np.int64)
    fx = gx - cx; fy = gy - cy
    best1 = np.full((size, size), np.inf)
    best2 = np.full((size, size), np.inf)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            nx = cx + dx; ny = cy + dy
            if tileable:
                px = pts_x[ny % cells, nx % cells]
                py = pts_y[ny % cells, nx % cells]
            else:
                px = pts_x[np.clip(ny, 0, cells - 1), np.clip(nx, 0, cells - 1)]
                py = pts_y[np.clip(ny, 0, cells - 1), np.clip(nx, 0, cells - 1)]
            ox = dx + px - fx
            oy = dy + py - fy
            d = np.sqrt(ox * ox + oy * oy)
            closer = d < best1
            best2 = np.where(closer, best1, np.minimum(best2, d))
            best1 = np.where(closer, d, best1)
    f1 = np.clip(best1 / 1.41421356237, 0.0, 1.0)
    f2m1 = np.clip((best2 - best1), 0.0, 1.0)
    if tileable:
        # Worley nearest-feature switches create derivative cusps where
        # Voronoi boundaries cross the tile seam. Smooth on the unique
        # periodic domain, then restore the duplicated terminal edges.
        def periodic_blur(field: np.ndarray, iterations: int = 2) -> np.ndarray:
            core = field[:-1, :-1].copy()
            for _ in range(iterations):
                for axis in (0, 1):
                    core = (
                        np.roll(core, 2, axis=axis)
                        + 4.0 * np.roll(core, 1, axis=axis)
                        + 6.0 * core
                        + 4.0 * np.roll(core, -1, axis=axis)
                        + np.roll(core, -2, axis=axis)
                    ) / 16.0
            result = np.empty_like(field)
            result[:-1, :-1] = core
            result[-1, :-1] = core[0, :]
            result[:-1, -1] = core[:, 0]
            result[-1, -1] = core[0, 0]
            return result
        f1 = periodic_blur(f1)
        f2m1 = periodic_blur(f2m1)
    return f1, f2m1


def periodic_1d_streak(size: int, seed: int, axis: int) -> np.ndarray:
    """Smooth 1D periodic field broadcast over the orthogonal axis."""
    if size < 3:
        raise ValueError("size must be >= 3")
    if axis not in (0, 1):
        raise ValueError("axis must be 0 or 1")
    cells = max(2, size // 8)
    rng = np.random.default_rng(seed)
    lattice = rng.random(cells, dtype=np.float64)
    coords = np.linspace(0.0, float(cells), size, endpoint=True)
    base = np.floor(coords).astype(np.int64)
    t = _fade(coords - base)
    values = lattice[base % cells] * (1.0 - t) + lattice[(base + 1) % cells] * t
    values[-1] = values[0]
    if axis == 0:
        return np.broadcast_to(values[:, None], (size, size)).copy()
    return np.broadcast_to(values[None, :], (size, size)).copy()
