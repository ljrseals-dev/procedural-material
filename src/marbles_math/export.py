from __future__ import annotations
import json
import struct
import zlib
from pathlib import Path
import numpy as np
from .generator import MaterialMaps


def _to_u8(array: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(array, 0.0, 1.0) * 255.0).astype(np.uint8)


def _from_u8(data: np.ndarray) -> np.ndarray:
    return data.astype(np.float64) / 255.0


def write_pgm(path: Path, image: np.ndarray) -> None:
    data = _to_u8(image)
    h, w = data.shape
    with path.open("wb") as f:
        f.write(f"P5\n{w} {h}\n255\n".encode("ascii"))
        f.write(data.tobytes())


def write_ppm(path: Path, image: np.ndarray) -> None:
    data = _to_u8(image)
    h, w, channels = data.shape
    if channels != 3:
        raise ValueError("PPM image must have three channels")
    with path.open("wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode("ascii"))
        f.write(data.tobytes())


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def write_png(path: Path, image: np.ndarray) -> None:
    """Write a PNG using only stdlib zlib. Supports 2D (gray) and 3D (RGB)."""
    if image.ndim == 2:
        data = _to_u8(image)
        h, w = data.shape
        color_type = 0
        channels = 1
    elif image.ndim == 3 and image.shape[2] == 3:
        data = _to_u8(image)
        h, w, _ = data.shape
        color_type = 2
        channels = 3
    else:
        raise ValueError("PNG expects (H,W) or (H,W,3)")

    raw = bytearray()
    row_bytes = w * channels
    for y in range(h):
        raw.append(0)  # filter type 0 (None)
        raw.extend(data[y].tobytes())

    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    png = bytearray()
    png.extend(b"\x89PNG\r\n\x1a\n")
    png.extend(_png_chunk(b"IHDR", ihdr))
    png.extend(_png_chunk(b"IDAT", zlib.compress(bytes(raw), level=6)))
    png.extend(_png_chunk(b"IEND", b""))
    Path(path).write_bytes(bytes(png))


def _read_header(f) -> tuple[bytes, int, int, int]:
    tokens: list[bytes] = []
    while len(tokens) < 4:
        line = f.readline()
        if not line:
            raise ValueError("unexpected EOF in header")
        line = line.split(b"#", 1)[0].strip()
        if not line:
            continue
        tokens.extend(line.split())
    magic = tokens[0]
    if magic not in (b"P5", b"P6"):
        raise ValueError(f"unsupported magic {magic!r}")
    w, h, maxval = int(tokens[1]), int(tokens[2]), int(tokens[3])
    if maxval != 255:
        raise ValueError("only maxval=255 is supported")
    return magic, w, h, maxval


def read_pgm(path: Path) -> np.ndarray:
    with Path(path).open("rb") as f:
        _, w, h, _ = _read_header(f)
        data = np.frombuffer(f.read(w * h), dtype=np.uint8)
    return _from_u8(data.reshape((h, w)))


def read_ppm(path: Path) -> np.ndarray:
    with Path(path).open("rb") as f:
        _, w, h, _ = _read_header(f)
        data = np.frombuffer(f.read(w * h * 3), dtype=np.uint8)
    return _from_u8(data.reshape((h, w, 3)))


def export_maps(maps: MaterialMaps, output_dir: str | Path,
                fmt: str = "ppm") -> list[Path]:
    """Export all maps. fmt in {'ppm', 'png'}."""
    if fmt not in ("ppm", "png"):
        raise ValueError("fmt must be 'ppm' or 'png'")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    ext_img, ext_gray = ("png", "png") if fmt == "png" else ("ppm", "pgm")
    writers = (write_png, write_png) if fmt == "png" else (write_ppm, write_pgm)

    outputs = []
    entries = [
        (f"albedo.{ext_img}", maps.albedo, writers[0]),
        (f"normal.{ext_img}", maps.normal, writers[0]),
        (f"roughness.{ext_gray}", maps.roughness, writers[1]),
        (f"height.{ext_gray}", maps.height, writers[1]),
        (f"snow-mask.{ext_gray}", maps.snow, writers[1]),
        (f"moss-mask.{ext_gray}", maps.moss, writers[1]),
    ]
    if maps.metallic is not None:
        entries.append((f"metallic.{ext_gray}", maps.metallic, writers[1]))
    if maps.ambient_occlusion is not None:
        entries.append((f"ambient-occlusion.{ext_gray}",
                        maps.ambient_occlusion, writers[1]))

    for name, image, writer in entries:
        path = out / name
        writer(path, image)
        outputs.append(path)
    return outputs


def export_gltf_material(maps: MaterialMaps, output_dir: str | Path,
                         material_name: str = "ProceduralMaterial") -> Path:
    """Write a glTF 2.0 fragment describing this material (no geometry)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    gltf = {
        "asset": {"version": "2.0", "generator": "marbles-math 0.3.0"},
        "materials": [{
            "name": material_name,
            "pbrMetallicRoughness": {
                "baseColorTexture": {"uri": "albedo.png"},
                "metallicRoughnessTexture": {"uri": "metallic.png"},
                "roughnessFactor": 1.0,
                "metallicFactor": 1.0,
            },
            "normalTexture": {"uri": "normal.png", "scale": 1.0},
            "occlusionTexture": {"uri": "ambient-occlusion.png", "strength": 1.0},
        }],
    }
    p = out / "material.gltf"
    p.write_text(json.dumps(gltf, indent=2))
    return p


def export_unreal_sidecar(maps: MaterialMaps, output_dir: str | Path,
                          material_name: str = "M_Procedural") -> Path:
    """Write a JSON sidecar Unreal can import for material-instance defaults."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sidecar = {
        "material": material_name,
        "engine": "UnrealEngine",
        "textures": {
            "BaseColor": "albedo.png",
            "Normal": "normal.png",
            "Roughness": "roughness.png",
            "Metallic": "metallic.png",
            "AmbientOcclusion": "ambient-occlusion.png",
            "Height": "height.png",
        },
        "parameters": {
            "NormalStrength": 1.0,
            "RoughnessScale": 1.0,
            "MetallicScale": 1.0,
            "AOScale": 1.0,
            "GreenChannelFlip": False,
        },
    }
    p = out / f"{material_name}.json"
    p.write_text(json.dumps(sidecar, indent=2))
    return p
