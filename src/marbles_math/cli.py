from __future__ import annotations
import argparse
import json
from pathlib import Path
from .families import generate_family, FAMILIES
from .recipes import MaterialRecipe, evaluate_recipe, load_recipe
from .export import export_maps, export_gltf_material, export_unreal_sidecar
from .metrics import calibration_report, material_diversity_report, generate_batch


def _unit(x: str) -> float:
    v = float(x)
    if not 0.0 <= v <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in [0,1], got {v}")
    return v


def _positive(x: str) -> float:
    v = float(x)
    if v <= 0.0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {v}")
    return v


def main() -> None:
    p = argparse.ArgumentParser(
        description="Generate stylized procedural PBR materials.")
    p.add_argument("--out", default="./material-output")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--family", default="stone",
                   choices=sorted(FAMILIES.keys()))
    p.add_argument("--recipe", default=None,
                   help="Path to a recipe JSON. Overrides --family.")
    p.add_argument("--tileable", action="store_true")
    p.add_argument("--format", dest="fmt", default="ppm",
                   choices=["ppm", "png"])
    p.add_argument("--gltf", action="store_true",
                   help="Write material.gltf alongside maps.")
    p.add_argument("--unreal", action="store_true",
                   help="Write Unreal sidecar JSON.")
    p.add_argument("--report", action="store_true")
    p.add_argument("--batch", type=int, default=0,
                   help="If >0, generate N deterministic seeds.")
    p.add_argument("--snow-coverage", type=_unit, default=0.0)
    p.add_argument("--snow-opacity", type=_unit, default=0.8)
    p.add_argument("--moss-density", type=_unit, default=0.0)
    p.add_argument("--normal-strength", type=_positive, default=None)
    p.add_argument("--texel-size", type=_positive, default=None)
    args = p.parse_args()

    if args.recipe:
        recipe = load_recipe(args.recipe)
        maps = evaluate_recipe(recipe)
        name = recipe.name
    else:
        params: dict = {}
        if args.family == "stone":
            params["snow_coverage"] = args.snow_coverage
            params["moss_density"] = args.moss_density
        if args.normal_strength is not None:
            params["normal_strength"] = args.normal_strength
        maps = generate_family(args.family, size=args.size, seed=args.seed,
                               tileable=args.tileable,
                               texel_size=args.texel_size, **params)
        name = args.family

    paths = export_maps(maps, args.out, fmt=args.fmt)
    for path in paths:
        print(path)

    if args.gltf:
        print(export_gltf_material(maps, args.out, material_name=f"M_{name}"))
    if args.unreal:
        print(export_unreal_sidecar(maps, args.out, material_name=f"M_{name}"))
    if args.report:
        rep = calibration_report(maps,
                                 target_snow=args.snow_coverage if args.family == "stone" else None,
                                 target_moss=args.moss_density if args.family == "stone" else None)
        rp = Path(args.out) / "calibration.json"
        rp.write_text(json.dumps(rep, indent=2))
        print(rp)
    if args.batch > 0:
        batch = generate_batch(args.family, args.batch, size=args.size,
                               batch_seed=args.seed, tileable=args.tileable)
        dr = material_diversity_report([m for _, m in batch])
        dp = Path(args.out) / "diversity.json"
        dp.write_text(json.dumps(dr, indent=2))
        print(dp)


if __name__ == "__main__":
    main()
