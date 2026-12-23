from __future__ import annotations
import argparse
import json
from pathlib import Path
from .generator import generate_material
from .export import export_maps
from .metrics import calibration_report, material_diversity_report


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
    p.add_argument("--snow-coverage", type=_unit, default=0.70)
    p.add_argument("--snow-opacity", type=_unit, default=0.21,
                   help="Deprecated alias: --snow-buildup is accepted.")
    p.add_argument("--snow-buildup", type=_unit, default=None,
                   help=argparse.SUPPRESS)
    p.add_argument("--moss-density", type=_unit, default=0.38)
    p.add_argument("--normal-strength", type=_positive, default=5.0)
    p.add_argument("--texel-size", type=_positive, default=None)
    p.add_argument("--tileable", action="store_true")
    p.add_argument("--report", action="store_true",
                   help="Emit calibration JSON alongside maps.")
    p.add_argument("--diversity-seeds", type=int, default=0,
                   help="If >0, generate N seeds and emit diversity report.")
    args = p.parse_args()

    snow_opacity = args.snow_opacity if args.snow_buildup is None else args.snow_buildup

    maps = generate_material(
        size=args.size, seed=args.seed,
        snow_coverage=args.snow_coverage,
        snow_opacity=snow_opacity,
        moss_density=args.moss_density,
        normal_strength=args.normal_strength,
        tileable=args.tileable,
        texel_size=args.texel_size,
    )
    paths = export_maps(maps, args.out)
    for path in paths:
        print(path)

    if args.report:
        rep = calibration_report(
            maps,
            target_snow=args.snow_coverage,
            target_moss=args.moss_density,
        )
        rp = Path(args.out) / "calibration.json"
        rp.write_text(json.dumps(rep, indent=2))
        print(rp)

    if args.diversity_seeds > 0:
        batch = [
            generate_material(
                size=args.size, seed=args.seed + i,
                snow_coverage=args.snow_coverage,
                snow_opacity=snow_opacity,
                moss_density=args.moss_density,
                normal_strength=args.normal_strength,
                tileable=args.tileable,
                texel_size=args.texel_size,
            )
            for i in range(args.diversity_seeds)
        ]
        dr = material_diversity_report(batch)
        dp = Path(args.out) / "diversity.json"
        dp.write_text(json.dumps(dr, indent=2))
        print(dp)


if __name__ == "__main__":
    main()
