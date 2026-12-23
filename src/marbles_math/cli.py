from __future__ import annotations
import argparse
import json
from pathlib import Path
from .generator import generate_material
from .families import generate_family, FAMILIES
from .export import export_maps, export_gltf_material, export_unreal_sidecar
from .metrics import calibration_report, material_diversity_report, generate_batch
from .graph import load_graph, evaluate_graph
from .recipes import load_recipe, evaluate_recipe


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
    p = argparse.ArgumentParser(description="Generate a stylized procedural PBR material.")
    p.add_argument("--out", default="./material-output")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--family", default="stone", choices=sorted(FAMILIES.keys()))
    p.add_argument("--snow-coverage", type=_unit, default=0.70)
    p.add_argument("--snow-opacity", type=_unit, default=0.21)
    p.add_argument("--snow-buildup", type=_unit, default=None, help=argparse.SUPPRESS)
    p.add_argument("--moss-density", type=_unit, default=0.38)
    p.add_argument("--normal-strength", type=_positive, default=5.0)
    p.add_argument("--tileable", action="store_true")
    p.add_argument("--format", choices=("png", "ppm"), default="png")
    p.add_argument("--gltf", action="store_true")
    p.add_argument("--unreal", action="store_true")
    p.add_argument("--report", action="store_true")
    p.add_argument("--batch", type=int, default=0,
                   help="If >0, generate N materials from batch_seed and write diversity.json")
    p.add_argument("--recipe", default=None, help="Path to MaterialGraph/Recipe JSON")
    args = p.parse_args()

    if args.validate_graph and not args.recipe:
        raise SystemExit("--validate-graph requires --recipe")
    snow_opacity = args.snow_opacity if args.snow_buildup is None else args.snow_buildup
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    recipe_targets = {}
    if args.recipe:
        try:
            g = load_graph(args.recipe)
            maps = evaluate_graph(g)
            name = g.family
            recipe_targets = dict(g.params)
            if g.nodes:
                for n in g.nodes:
                    if n.type == "snow":
                        recipe_targets["snow_coverage"] = n.params.get("coverage", recipe_targets.get("snow_coverage"))
                    if n.type == "moss":
                        recipe_targets["moss_density"] = n.params.get("density", recipe_targets.get("moss_density"))
        except Exception:
            r = load_recipe(args.recipe)
            maps = evaluate_recipe(r)
            name = r.name
            recipe_targets = dict(r.params)
    else:
        name = args.family
        if args.family == "stone":
            maps = generate_material(
                size=args.size, seed=args.seed, tileable=args.tileable,
                snow_coverage=args.snow_coverage, snow_opacity=snow_opacity,
                moss_density=args.moss_density, normal_strength=args.normal_strength,
            )
        else:
            maps = generate_family(
                args.family, size=args.size, seed=args.seed, tileable=args.tileable,
                normal_strength=args.normal_strength,
            )

    paths = export_maps(maps, out, fmt=args.format)
    for path in paths:
        print(path)

    if args.gltf:
        print(export_gltf_material(maps, out, material_name=f"M_{name}", fmt=args.format))
    if args.unreal:
        if args.format != "png":
            raise SystemExit("--unreal requires --format png")
        print(export_unreal_sidecar(maps, out, material_name=f"M_{name}", fmt="png"))

    if args.report:
        target_snow = recipe_targets.get("snow_coverage", args.snow_coverage if name == "stone" else None)
        target_moss = recipe_targets.get("moss_density", args.moss_density if name == "stone" else None)
        rep = calibration_report(maps, target_snow=target_snow, target_moss=target_moss)
        rp = out / "calibration.json"
        rp.write_text(json.dumps(rep, indent=2))
        print(rp)

    if args.batch > 0:
        if args.recipe:
            # Honor recipe family/params for batch
            batch = generate_batch(name, args.batch, size=args.size,
                                   batch_seed=args.seed, tileable=args.tileable)
        else:
            batch = generate_batch(args.family, args.batch, size=args.size,
                                   batch_seed=args.seed, tileable=args.tileable)
        dr = material_diversity_report([m for _, m in batch])
        dp = out / "diversity.json"
        dp.write_text(json.dumps(dr, indent=2))
        print(dp)


if __name__ == "__main__":
    main()
