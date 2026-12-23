"""Deterministic NumPy reference PBR approximation.

This is a compact diagnostic renderer, not a physically exact path tracer.
It consumes MaterialMaps directly and uses a fixed GGX-style direct-light
approximation with Schlick Fresnel, Lambert diffuse, and AO-modulated ambient.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .generator import MaterialMaps
from .export import write_png
from .families import FAMILIES, generate_family


def _sample(image: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    x = np.clip((u % 1.0 * (w - 1)).astype(int), 0, w - 1)
    y = np.clip(((1.0 - v) % 1.0 * (h - 1)).astype(int), 0, h - 1)
    return image[y, x]


def _shade(maps: MaterialMaps, uv_u: np.ndarray, uv_v: np.ndarray,
           geometric_normal: np.ndarray, light_position=(3.0, 4.0, 5.0),
           camera_position=(0.0, 0.0, 4.0)) -> np.ndarray:
    albedo = _sample(maps.albedo, uv_u, uv_v)
    rough = np.clip(_sample(maps.roughness, uv_u, uv_v), 0.04, 1.0)
    metal = np.clip(_sample(maps.metallic if maps.metallic is not None else np.zeros_like(maps.roughness), uv_u, uv_v), 0, 1)
    ao = _sample(maps.ambient_occlusion if maps.ambient_occlusion is not None else np.ones_like(maps.roughness), uv_u, uv_v)
    tangent_normal = _sample(maps.normal, uv_u, uv_v) * 2.0 - 1.0
    n = geometric_normal + 0.22 * tangent_normal
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
    p = np.stack((uv_u * 2 - 1, uv_v * 2 - 1, np.zeros_like(uv_u)), axis=-1)
    light = np.asarray(light_position, dtype=np.float64) - p
    view = np.asarray(camera_position, dtype=np.float64) - p
    light /= np.maximum(np.linalg.norm(light, axis=-1, keepdims=True), 1e-8)
    view /= np.maximum(np.linalg.norm(view, axis=-1, keepdims=True), 1e-8)
    halfv = light + view
    halfv /= np.maximum(np.linalg.norm(halfv, axis=-1, keepdims=True), 1e-8)
    ndl = np.maximum(np.sum(n * light, axis=-1), 0.0)
    ndv = np.maximum(np.sum(n * view, axis=-1), 1e-4)
    ndh = np.maximum(np.sum(n * halfv, axis=-1), 0.0)
    vdh = np.maximum(np.sum(view * halfv, axis=-1), 0.0)
    alpha = rough * rough
    a2 = alpha * alpha
    denom = np.maximum(np.pi * (ndh * ndh * (a2 - 1.0) + 1.0) ** 2, 1e-7)
    distribution = a2 / denom
    k = (rough + 1.0) ** 2 / 8.0
    geometry = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k))
    f0 = 0.04 * (1.0 - metal[..., None]) + albedo * metal[..., None]
    fresnel = f0 + (1.0 - f0) * (1.0 - vdh[..., None]) ** 5
    spec = distribution[..., None] * geometry[..., None] * fresnel / np.maximum(4.0 * ndv[..., None] * ndl[..., None], 1e-5)
    diffuse = (1.0 - metal[..., None]) * (1.0 - fresnel) * albedo / np.pi
    direct = (diffuse + spec) * ndl[..., None] * 3.2
    ambient = albedo * (0.12 + 0.20 * ao[..., None]) * (1.0 - metal[..., None])
    linear = np.clip(direct + ambient, 0.0, None)
    return np.clip(linear / (1.0 + linear), 0.0, 1.0) ** (1.0 / 2.2)


def render_sphere(maps: MaterialMaps, size: int = 384, light_position=(3.0, 4.0, 5.0), camera_position=(0.0, 0.0, 4.0)) -> np.ndarray:
    axis = np.linspace(-1.0, 1.0, size)
    x, y = np.meshgrid(axis, -axis, indexing="xy")
    r2 = x*x + y*y
    mask = r2 <= 1.0
    z = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
    n = np.stack((x, y, z), axis=-1)
    u = (np.arctan2(y, x) / (2*np.pi)) % 1.0
    v = np.arccos(np.clip(z, -1, 1)) / np.pi
    out = np.full((size, size, 3), 0.035, dtype=np.float64)
    shaded = _shade(maps, u, v, n, light_position, camera_position)
    out[mask] = shaded[mask]
    return out


def render_plane(maps: MaterialMaps, size: int = 384, repeat: float = 2.0, light_position=(3.0, 4.0, 5.0), camera_position=(0.0, 0.0, 4.0)) -> np.ndarray:
    axis = np.linspace(0.0, repeat, size, endpoint=False)
    u, v = np.meshgrid(axis, axis, indexing="xy")
    n = np.zeros((size, size, 3), dtype=np.float64)
    n[..., 2] = 1.0
    return _shade(maps, u, v, n, light_position, camera_position)


def render_previews(maps: MaterialMaps, output_dir: str | Path,
                    material_name: str = "material", size: int = 384,
                    light_position=(3.0, 4.0, 5.0),
                    camera_position=(0.0, 0.0, 4.0)) -> dict:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sphere = render_sphere(maps, size, light_position, camera_position)
    plane = render_plane(maps, size, light_position=light_position, camera_position=camera_position)
    sphere_path, plane_path = out / f"{material_name}-sphere.png", out / f"{material_name}-plane.png"
    write_png(sphere_path, sphere)
    write_png(plane_path, plane)
    report = {
        "schema": "marbles-math.render-report.v1",
        "renderer": "marbles_math.renderer.numpy_ggx_approximation",
        "physically_exact": False, "size": size,
        "lighting": {"light_position": list(light_position), "camera_position": list(camera_position),
                     "ambient": "AO-modulated constant approximation"},
        "inputs": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in maps.all_fields().items()},
        "previews": {"sphere": sphere_path.name, "plane": plane_path.name},
        "status": "PASS",
    }
    report_path = out / f"{material_name}-render-report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True))
    report["report"] = report_path.name
    return report


def render_reference_scenes(output_dir: str | Path, size: int = 384,
                            seed: int = 42, tileable: bool = True) -> dict:
    """Generate matching sphere/plane previews for all eight built-in families."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    scenes = {}
    for family in sorted(FAMILIES):
        maps = generate_family(family, size=size, seed=seed, tileable=tileable)
        scenes[family] = render_previews(maps, root / family,
                                         material_name=family, size=size)
    return {"schema": "marbles-math.reference-scenes.v1",
            "settings": {"size": size, "seed": seed, "tileable": tileable},
            "families": scenes}
