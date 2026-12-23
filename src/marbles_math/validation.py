"""Numerical material and periodic-boundary validation (M15).

Validity checks are hard gates; distribution statistics are descriptive only.
The periodicity check compares opposing texel boundaries and high-order
one-sided derivative estimates. It does not make non-periodic textures periodic.
"""
from __future__ import annotations
import hashlib
from typing import Any
import numpy as np
from .generator import MaterialMaps


def _edge_pair(a: np.ndarray, axis: int):
    first = np.take(a, 0, axis=axis)
    last = np.take(a, -1, axis=axis)
    return first, last


def periodicity_report(array: np.ndarray, tolerance: float = 1e-6,
                       derivative_tolerance: float = 5e-2,
                       relative_derivative_tolerance: float = 1e-1,
                       vector_mode: bool = False) -> dict[str, Any]:
    a = np.asarray(array, dtype=np.float64)
    if a.ndim < 2 or min(a.shape[:2]) < 6:
        return {"status": "UNSUPPORTED", "reason": "requires at least 6x6 spatial data for derivative estimates"}
    results = []
    for axis in (0, 1):
        first, last = _edge_pair(a, axis)
        value_delta = (np.linalg.norm(first - last, axis=-1)
                       if vector_mode else np.abs(first - last))
        # Compare the forward difference at the first edge with the backward
        # difference at the last edge; this is a seam-gradient continuity test.
        near_first = np.take(a, 1, axis=axis)
        near_last = np.take(a, -2, axis=axis)
        f2 = np.take(a, 2, axis=axis)
        f3 = np.take(a, 3, axis=axis)
        f4 = np.take(a, 4, axis=axis)
        f5 = np.take(a, 5, axis=axis)
        b2 = np.take(a, -3, axis=axis)
        b3 = np.take(a, -4, axis=axis)
        b4 = np.take(a, -5, axis=axis)
        b5 = np.take(a, -6, axis=axis)
        # Six-point one-sided finite differences. This is exact for a
        # quintic segment (the interpolation used by value_noise) and has
        # substantially lower truncation error than a first/second-order pair.
        d0 = (-137.0 * first + 300.0 * near_first - 300.0 * f2
              + 200.0 * f3 - 75.0 * f4 + 12.0 * f5) / 60.0
        d1 = (137.0 * last - 300.0 * near_last + 300.0 * b2
              - 200.0 * b3 + 75.0 * b4 - 12.0 * b5) / 60.0
        if vector_mode:
            # Normal maps are unit vectors: compare angular change per texel
            # on each side of the seam, not independent RGB-channel slopes.
            n0 = first / np.maximum(np.linalg.norm(first, axis=-1, keepdims=True), 1e-8)
            n1 = near_first / np.maximum(np.linalg.norm(near_first, axis=-1, keepdims=True), 1e-8)
            n_last = last / np.maximum(np.linalg.norm(last, axis=-1, keepdims=True), 1e-8)
            n_prev = near_last / np.maximum(np.linalg.norm(near_last, axis=-1, keepdims=True), 1e-8)
            d0 = np.arccos(np.clip(np.sum(n0 * n1, axis=-1), -1.0, 1.0))
            d1 = np.arccos(np.clip(np.sum(n_last * n_prev, axis=-1), -1.0, 1.0))
            derivative_delta = np.abs(d0 - d1)
            derivative_scale = np.maximum(d0, d1)
        else:
            derivative_delta = np.abs(d0 - d1)
            derivative_scale = np.maximum(np.abs(d0), np.abs(d1))
        relative_delta = derivative_delta / np.maximum(
            derivative_scale, 1e-8
        )
        derivative_pass = bool(np.all(
            (derivative_delta <= derivative_tolerance)
            | (relative_delta <= relative_derivative_tolerance)
        ))
        results.append({
            "axis": axis,
            "max_boundary_difference": float(value_delta.max(initial=0.0)),
            "mean_boundary_difference": float(value_delta.mean()),
            "max_boundary_derivative_difference": float(derivative_delta.max(initial=0.0)),
            "mean_boundary_derivative_difference": float(derivative_delta.mean()),
            "max_boundary_derivative_relative_difference": float(relative_delta.max(initial=0.0)),
            "mean_boundary_derivative_relative_difference": float(relative_delta.mean()),
            "value_tolerance": float(tolerance),
            "derivative_tolerance": float(derivative_tolerance),
            "relative_derivative_tolerance": float(relative_derivative_tolerance),
            "value_pass": bool(value_delta.max(initial=0.0) <= tolerance),
            "derivative_pass": derivative_pass,
        })
    passed = all(x["value_pass"] and x["derivative_pass"] for x in results)
    return {"status": "PASS" if passed else "FAIL", "axes": results}


def validate_material(maps: MaterialMaps, *, periodic: bool = False,
                      seed: int | None = None, family: str | None = None,
                      graph_id: str | None = None, recipe_id: str | None = None,
                      params: dict | None = None,
                      export_validation: dict | None = None,
                      renderer_configuration: dict | None = None,
                      preview_files: dict | list | None = None) -> dict[str, Any]:
    fields = maps.all_fields()
    map_reports = {}
    failures = []
    for name, value in fields.items():
        a = np.asarray(value)
        finite = bool(np.isfinite(a).all())
        lo = float(np.nanmin(a)) if a.size else None
        hi = float(np.nanmax(a)) if a.size else None
        expected_channels = 3 if name in ("albedo", "normal") else None
        channel_ok = (a.ndim == 3 and a.shape[2] == expected_channels) if expected_channels else a.ndim == 2
        shape_ok = channel_ok and a.shape[:2] == maps.height.shape
        range_ok = finite and (lo is not None) and lo >= -1e-7 and hi <= 1.0 + 1e-7
        digest = hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
        item = {"dimensions": list(a.shape), "dtype": str(a.dtype),
                "finite": finite, "minimum": lo, "maximum": hi,
                "sha256": digest, "status": "PASS" if finite and shape_ok and range_ok else "FAIL"}
        if periodic:
            item["periodicity"] = periodicity_report(
                a * 2.0 - 1.0 if name == "normal" else a,
                vector_mode=(name == "normal"),
            )
            if item["periodicity"]["status"] != "PASS":
                item["status"] = "FAIL"
        map_reports[name] = item
        if item["status"] == "FAIL":
            failures.append(name)
    normal = np.asarray(maps.normal, dtype=np.float64)
    normal_len = np.linalg.norm(normal * 2.0 - 1.0, axis=-1) if normal.ndim == 3 and normal.shape[-1] == 3 else np.array([])
    normal_valid = bool(normal_len.size and np.isfinite(normal_len).all() and
                        np.all((normal_len > 0.90) & (normal_len < 1.10)))
    if not normal_valid:
        failures.append("normal-vector-validity")
    scalar_ranges = {}
    for key in ("roughness", "metallic", "ambient_occlusion"):
        value = getattr(maps, key)
        if value is None:
            scalar_ranges[key] = {"status": "UNSUPPORTED"}
        else:
            a = np.asarray(value)
            ok = bool(np.isfinite(a).all() and a.min() >= -1e-7 and a.max() <= 1.0 + 1e-7)
            scalar_ranges[key] = {"status": "PASS" if ok else "FAIL",
                                  "minimum": float(a.min()), "maximum": float(a.max())}
            if not ok:
                failures.append(key)
    status = "FAIL" if failures else "PASS"
    return {
        "schema": "marbles-math.material-validation.v1", "status": status,
        "material_family": family, "seed": seed,
        "dimensions": list(maps.height.shape),
        "graph_id": graph_id, "recipe_id": recipe_id,
        "generation_parameters": params or {},
        "maps": map_reports, "normal_vectors": {
            "status": "PASS" if normal_valid else "FAIL",
            "length_min": float(normal_len.min()) if normal_len.size else None,
            "length_max": float(normal_len.max()) if normal_len.size else None,
        },
        "scalar_ranges": scalar_ranges,
        "export_validation": export_validation or {"status": "NOT RUN"},
        "renderer_configuration": renderer_configuration or {"status": "NOT RUN"},
        "preview_files": preview_files or [],
        "hard_failures": failures,
        "quality_metrics": {
            "albedo_mean": [float(x) for x in maps.albedo.reshape(-1, 3).mean(axis=0)],
            "height_mean": float(maps.height.mean()),
            "height_std": float(maps.height.std()),
        },
    }
