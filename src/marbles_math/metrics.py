from __future__ import annotations
import numpy as np
from .generator import MaterialMaps


def _hist(im: np.ndarray, bins: int = 32) -> np.ndarray:
    a = im.ravel()
    if a.size == 0:
        return np.zeros(bins, dtype=np.float64)
    h, _ = np.histogram(a, bins=bins, range=(0.0, 1.0))
    s = h.sum()
    return h.astype(np.float64) / s if s > 0 else h.astype(np.float64)


def histogram_distance(a: np.ndarray, b: np.ndarray, bins: int = 32) -> float:
    """L1 distance between normalized histograms, in [0, 2]."""
    ha, hb = _hist(a, bins), _hist(b, bins)
    return float(np.abs(ha - hb).sum())


def _downsample(im: np.ndarray, target: int = 16) -> np.ndarray:
    h, w = im.shape[:2]
    ys = np.linspace(0, h, target, endpoint=False).astype(int)
    xs = np.linspace(0, w, target, endpoint=False).astype(int)
    return im[np.ix_(ys, xs)] if im.ndim == 2 else im[np.ix_(ys, xs, range(im.shape[2]))]


def structure_distance(a: np.ndarray, b: np.ndarray, target: int = 16) -> float:
    """Mean absolute difference between downsampled fields, in [0, 1]."""
    if a.shape != b.shape:
        raise ValueError("arrays must share shape")
    da, db = _downsample(a, target), _downsample(b, target)
    return float(np.abs(da - db).mean())


def radial_energy(im: np.ndarray, bins: int = 32) -> np.ndarray:
    """Normalized radial power spectrum (DC excluded)."""
    if im.ndim != 2:
        raise ValueError("radial_energy expects a 2D field")
    f = np.fft.fftshift(np.fft.fft2(im - im.mean()))
    p = np.abs(f) ** 2
    h, w = p.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.indices(p.shape)
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    rmax = r.max()
    if rmax == 0:
        return np.zeros(bins)
    idx = np.clip((r / rmax * bins).astype(int), 0, bins - 1)
    out = np.bincount(idx.ravel(), weights=p.ravel(), minlength=bins)
    s = out.sum()
    return out / s if s > 0 else out


def material_diversity_report(maps: list[MaterialMaps], bins: int = 32) -> dict:
    """Pairwise diversity metrics across a set of materials."""
    n = len(maps)
    if n < 2:
        return {"pairs": 0, "histogram": 0.0, "structure": 0.0,
                "radial": 0.0, "coverage_spread": 0.0}
    hd, sd, rd = [], [], []
    for i in range(n):
        for j in range(i + 1, n):
            hd.append(histogram_distance(maps[i].albedo, maps[j].albedo, bins))
            sd.append(structure_distance(maps[i].height, maps[j].height))
            rd.append(float(np.abs(
                radial_energy(maps[i].height, bins) -
                radial_energy(maps[j].height, bins)
            ).sum()))
    snow_means = np.array([m.snow.mean() for m in maps])
    moss_means = np.array([m.moss.mean() for m in maps])
    return {
        "pairs": n * (n - 1) // 2,
        "histogram": float(np.mean(hd)),
        "structure": float(np.mean(sd)),
        "radial": float(np.mean(rd)),
        "snow_coverage_mean": float(snow_means.mean()),
        "moss_coverage_mean": float(moss_means.mean()),
        "coverage_spread": float(snow_means.std() + moss_means.std()),
    }


def calibration_report(maps: MaterialMaps,
                       target_snow: float | None = None,
                       target_moss: float | None = None) -> dict:
    """Per-material coverage report against optional targets."""
    snow_cov = float(maps.snow.mean())
    moss_cov = float(maps.moss.mean())
    out = {
        "snow_coverage": snow_cov,
        "moss_coverage": moss_cov,
        "height_mean": float(maps.height.mean()),
        "height_std": float(maps.height.std()),
        "albedo_mean": [float(x) for x in maps.albedo.reshape(-1, 3).mean(0)],
    }
    if target_snow is not None:
        out["snow_error"] = snow_cov - target_snow
    if target_moss is not None:
        out["moss_error"] = moss_cov - target_moss
    return out
