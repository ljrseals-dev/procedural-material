from __future__ import annotations
import hashlib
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
    if image.ndim == 2:
        data = _to_u8(image); h, w = data.shape
        color_type, channels = 0, 1
    elif image.ndim == 3 and image.shape[2] == 3:
        data = _to_u8(image); h, w, _ = data.shape
        color_type, channels = 2, 3
    else:
        raise ValueError("PNG expects (H,W) or (H,W,3)")
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        raw.extend(data[y].tobytes())
    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    png = bytearray(b"\x89PNG\r\n\x1a\n")
    png.extend(_png_chunk(b"IHDR", ihdr))
    png.extend(_png_chunk(b"IDAT", zlib.compress(bytes(raw), level=6)))
    png.extend(_png_chunk(b"IEND", b""))
    Path(path).write_bytes(bytes(png))


def read_png(path: Path) -> np.ndarray:
    """Independent PNG reader (validates our own writer + glTF references)."""
    raw = Path(path).read_bytes()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    pos = 8
    w = h = color_type = None
    idat = bytearray()
    while pos < len(raw):
        length = struct.unpack(">I", raw[pos:pos + 4])[0]
        tag = raw[pos + 4:pos + 8]
        data = raw[pos + 8:pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            w, h, bit, color_type, comp, filt, inter = struct.unpack(">IIBBBBB", data)
            if bit != 8 or comp != 0 or filt != 0 or inter != 0:
                raise ValueError("unsupported PNG encoding")
        elif tag == b"IDAT":
            idat.extend(data)
        elif tag == b"IEND":
            break
    if w is None:
        raise ValueError("missing IHDR")
    channels = {0: 1, 2: 3}[color_type]
    inflated = zlib.decompress(bytes(idat))
    stride = w * channels
    rows = []
    idx = 0
    for _ in range(h):
        if inflated[idx] != 0:
            raise ValueError("only filter 0 is supported")
        idx += 1
        rows.append(inflated[idx:idx + stride])
        idx += stride
    data = np.frombuffer(b"".join(rows), dtype=np.uint8)
    if channels == 1:
        return _from_u8(data.reshape((h, w)))
    return _from_u8(data.reshape((h, w, 3)))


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


def pack_orm(maps: MaterialMaps) -> np.ndarray:
    """glTF metallicRoughness texture: R=occlusion, G=roughness, B=metallic."""
    r = maps.ambient_occlusion if maps.ambient_occlusion is not None else np.ones_like(maps.roughness)
    g = maps.roughness
    b = maps.metallic if maps.metallic is not None else np.zeros_like(maps.roughness)
    return np.stack((r, g, b), axis=-1)


def export_maps(maps: MaterialMaps, output_dir: str | Path,
                fmt: str = "png") -> list[Path]:
    """Export all maps. fmt in {'png', 'ppm'}. PNG is the canonical format."""
    if fmt not in ("ppm", "png"):
        raise ValueError("fmt must be 'ppm' or 'png'")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ext_img, ext_gray = ("png", "png") if fmt == "png" else ("ppm", "pgm")
    w_img, w_gray = (write_png, write_png) if fmt == "png" else (write_ppm, write_pgm)

    entries = [
        (f"albedo.{ext_img}", maps.albedo, w_img),
        (f"normal.{ext_img}", maps.normal, w_img),
        (f"roughness.{ext_gray}", maps.roughness, w_gray),
        (f"height.{ext_gray}", maps.height, w_gray),
        (f"snow-mask.{ext_gray}", maps.snow, w_gray),
        (f"moss-mask.{ext_gray}", maps.moss, w_gray),
    ]
    if maps.metallic is not None:
        entries.append((f"metallic.{ext_gray}", maps.metallic, w_gray))
    if maps.ambient_occlusion is not None:
        entries.append((f"ambient-occlusion.{ext_gray}", maps.ambient_occlusion, w_gray))
        entries.append((f"orm.{ext_img}", pack_orm(maps), w_img))
    out_paths = []
    for name, image, writer in entries:
        p = out / name
        writer(p, image)
        out_paths.append(p)
    return out_paths


def _uri_for(fmt: str, base: str) -> str:
    return f"{base}.png" if fmt == "png" else f"{base}.{'ppm' if base in ('albedo', 'normal', 'orm') else 'pgm'}"


def export_gltf_material(maps: MaterialMaps, output_dir: str | Path,
                         material_name: str = "ProceduralMaterial",
                         fmt: str = "png") -> Path:
    """Write a schema-valid glTF 2.0 material fragment.

    Requires the exported files to exist in output_dir (call export_maps first
    with the same fmt). Raises if referenced files are missing.
    """
    if fmt != "png":
        raise ValueError("glTF image URIs require PNG; PPM is not a glTF core image format")
    out = Path(output_dir)
    uri_albedo = _uri_for(fmt, "albedo")
    uri_normal = _uri_for(fmt, "normal")
    uri_orm = _uri_for(fmt, "orm")
    for u in (uri_albedo, uri_normal, uri_orm):
        if not (out / u).exists():
            raise FileNotFoundError(f"glTF references missing file {u}; "
                                    f"call export_maps(..., fmt={fmt!r}) first")

    gltf = {
        "asset": {"version": "2.0", "generator": "marbles-math 0.4.0"},
        "images": [
            {"uri": uri_albedo},
            {"uri": uri_normal},
            {"uri": uri_orm},
        ],
        "samplers": [
            {"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}
        ],
        "textures": [
            {"source": 0, "sampler": 0},
            {"source": 1, "sampler": 0},
            {"source": 2, "sampler": 0},
        ],
        "materials": [{
            "name": material_name,
            "extras": {"marblesMath": {
                "ormChannels": {"R": "ambientOcclusion", "G": "roughness", "B": "metallic"},
                "imageSha256": {u: hashlib.sha256((out / u).read_bytes()).hexdigest()
                                for u in (uri_albedo, uri_normal, uri_orm)},
            }},
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicRoughnessTexture": {"index": 2},
                "roughnessFactor": 1.0,
                "metallicFactor": 1.0,
            },
            "normalTexture": {"index": 1, "scale": 1.0},
            "occlusionTexture": {"index": 2, "strength": 1.0},
        }],
    }
    p = out / "material.gltf"
    p.write_text(json.dumps(gltf, indent=2))
    return p


def export_unreal_sidecar(maps: MaterialMaps, output_dir: str | Path,
                          material_name: str = "M_Procedural",
                          fmt: str = "png") -> Path:
    """Unreal sidecar: JSON descriptor with SHA-256 of each referenced file.

    Scope note: this is a *descriptor* for an Unreal import script to consume.
    It is not an .uasset and does not perform import. Only PNG is supported
    for Unreal; pass fmt='png'.
    """
    if fmt != "png":
        raise ValueError("Unreal sidecar requires fmt='png'")
    out = Path(output_dir)
    files = {
        "BaseColor": "albedo.png",
        "Normal": "normal.png",
        "ORM": "orm.png",
        "Roughness": "roughness.png",
        "Metallic": "metallic.png",
        "AmbientOcclusion": "ambient-occlusion.png",
        "Height": "height.png",
    }
    missing = [v for v in files.values() if not (out / v).exists()]
    if missing:
        raise FileNotFoundError(f"Unreal sidecar references missing files: {missing}")
    hashes = {k: hashlib.sha256((out / v).read_bytes()).hexdigest()
              for k, v in files.items()}
    sidecar = {
        "material": material_name,
        "engine": "UnrealEngine",
        "scope": "descriptor-only; no .uasset; import handled by caller",
        "format": "png",
        "textures": files,
        "sha256": hashes,
        "parameters": {
            "NormalStrength": 1.0,
            "RoughnessScale": 1.0,
            "MetallicScale": 1.0,
            "AOScale": 1.0,
            "GreenChannelFlip": False
        },
    }
    p = out / f"{material_name}.json"
    p.write_text(json.dumps(sidecar, indent=2))
    return p
