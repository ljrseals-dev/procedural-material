from __future__ import annotations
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


def _read_header(f) -> tuple[int, int, int, int]:
    """Parse P5/P6 header; return (magic, w, h, maxval)."""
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


def export_maps(maps: MaterialMaps, output_dir: str | Path) -> list[Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    outputs = []
    for name, image, writer in [
        ("albedo.ppm", maps.albedo, write_ppm),
        ("normal.ppm", maps.normal, write_ppm),
        ("roughness.pgm", maps.roughness, write_pgm),
        ("height.pgm", maps.height, write_pgm),
        ("snow-mask.pgm", maps.snow, write_pgm),
        ("moss-mask.pgm", maps.moss, write_pgm),
    ]:
        path = out / name
        writer(path, image)
        outputs.append(path)
    return outputs
