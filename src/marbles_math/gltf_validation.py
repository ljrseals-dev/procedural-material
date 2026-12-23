"""Local structural acceptance for the emitted glTF material document."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any


def validate_gltf(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    errors: list[str] = []
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"status": "FAIL", "errors": [f"invalid JSON: {exc}"]}
    asset = doc.get("asset")
    if not isinstance(asset, dict) or asset.get("version") != "2.0":
        errors.append("asset.version must be '2.0'")
    for key in ("images", "samplers", "textures", "materials"):
        if not isinstance(doc.get(key), list):
            errors.append(f"{key} must be an array")
    images, samplers = doc.get("images", []), doc.get("samplers", [])
    textures, materials = doc.get("textures", []), doc.get("materials", [])
    image_dimensions = []
    for i, image in enumerate(images):
        uri = image.get("uri") if isinstance(image, dict) else None
        if not isinstance(uri, str) or not uri:
            errors.append(f"images[{i}] requires uri")
        elif uri.startswith(("http://", "https://", "/")) or ".." in Path(uri).parts:
            errors.append(f"images[{i}] uri must be a safe relative path")
        elif Path(uri).suffix.lower() not in (".png", ".jpg", ".jpeg"):
            errors.append(f"images[{i}] has unsupported glTF image format: {uri}")
        elif not (p.parent / uri).is_file():
            errors.append(f"images[{i}] file missing: {uri}")
        elif Path(uri).suffix.lower() == ".png":
            try:
                from .export import read_png
                decoded = read_png(p.parent / uri)
                image_dimensions.append(tuple(decoded.shape[:2]))
            except Exception as exc:
                errors.append(f"images[{i}] PNG validation failed: {exc}")
    if image_dimensions and len(set(image_dimensions)) != 1:
        errors.append("referenced PNG images have inconsistent dimensions")
    if not samplers:
        errors.append("samplers must contain at least one sampler for this material export")
    for i, tex in enumerate(textures):
        if not isinstance(tex, dict) or not isinstance(tex.get("source"), int) or not 0 <= tex["source"] < len(images):
            errors.append(f"textures[{i}].source is out of range")
        if isinstance(tex, dict) and "sampler" in tex and (not isinstance(tex["sampler"], int) or not 0 <= tex["sampler"] < len(samplers)):
            errors.append(f"textures[{i}].sampler is out of range")
    def texture_ref(obj, label):
        if not isinstance(obj, dict) or not isinstance(obj.get("index"), int) or not 0 <= obj["index"] < len(textures):
            errors.append(f"{label} texture index is out of range")
    for i, mat in enumerate(materials):
        if not isinstance(mat, dict):
            errors.append(f"materials[{i}] must be object"); continue
        extras = mat.get("extras", {}).get("marblesMath", {})
        expected_orm = {"R": "ambientOcclusion", "G": "roughness", "B": "metallic"}
        if extras.get("ormChannels") != expected_orm:
            errors.append(f"materials[{i}] ORM channel convention missing or incorrect")
        image_hashes = extras.get("imageSha256", {})
        for uri in (image.get("uri") for image in images if isinstance(image, dict)):
            if uri and uri in image_hashes and (p.parent / uri).is_file():
                actual = __import__("hashlib").sha256((p.parent / uri).read_bytes()).hexdigest()
                if image_hashes[uri] != actual:
                    errors.append(f"image SHA-256 mismatch: {uri}")
        if not image_hashes:
            errors.append(f"materials[{i}] exported image SHA-256 metadata is missing")
        pbr = mat.get("pbrMetallicRoughness", {})
        for field in ("baseColorTexture", "metallicRoughnessTexture"):
            if field not in pbr:
                errors.append(f"materials[{i}].pbrMetallicRoughness.{field} is required")
            else:
                texture_ref(pbr[field], f"materials[{i}].{field}")
        for field in ("normalTexture", "occlusionTexture"):
            if field not in mat:
                errors.append(f"materials[{i}].{field} is required")
            else:
                texture_ref(mat[field], f"materials[{i}].{field}")
    # Independent validator is intentionally reported separately; this function
    # is only a local structural check and does not claim Khronos validation.
    return {"status": "PASS" if not errors else "FAIL", "errors": errors,
            "independent_validator": "NOT RUN", "path": str(p)}
