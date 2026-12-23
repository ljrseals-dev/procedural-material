from __future__ import annotations
import argparse
import json
from pathlib import Path

from .generator import generate_material
from .families import generate_family, FAMILIES
from .export import export_maps, export_gltf_material, export_unreal_sidecar
from .metrics import calibration_report, material_diversity_report, generate_batch
from .graph import load_graph, evaluate_graph, validate_graph
from .validation import validate_material
from .renderer import render_previews, render_reference_scenes
from .gltf_validation import validate_gltf
from .graph_batch import generate_graph_batch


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
    p = argparse.ArgumentParser(description="Generate, validate, and render a procedural PBR material.")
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
    p.add_argument("--validate", action="store_true", help="Write numerical material validation report")
    p.add_argument("--validate-graph", action="store_true", help="Validate graph supplied by --recipe")
    p.add_argument("--validate-gltf", action="store_true", help="Validate exported material.gltf")
    p.add_argument("--render", action="store_true", help="Render deterministic sphere and plane previews")
    p.add_argument("--reference-scenes", action="store_true", help="Render reference previews for all eight families")
    p.add_argument("--batch", type=int, default=0,
                   help="Generate N samples; graph recipes are evaluated as full graphs")
    p.add_argument("--recipe", default=None, help="Path to MaterialGraph/legacy Recipe JSON")
    args = p.parse_args()

    if args.size < 16:
        p.error("--size must be >= 16")
    if args.batch < 0:
        p.error("--batch must be >= 0")
    if args.validate_graph and not args.recipe:
        p.error("--validate-graph requires --recipe")
    if args.gltf and args.format != "png":
        p.error("--gltf requires --format png (PPM is not a glTF core image format)")
    if args.unreal and args.format != "png":
        p.error("--unreal requires --format png")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    graph = None
    recipe_targets = {}
    if args.recipe:
        graph = load_graph(args.recipe)
        errors = validate_graph(graph)
        if args.validate_graph:
            graph_report = {"status": "PASS" if not errors else "FAIL", "errors": errors}
            graph_path = out / "graph-validation.json"
            graph_path.write_text(json.dumps(graph_report, indent=2))
            print(f"{graph_report['status']}: graph validation -> {graph_path}")
        if errors:
            raise SystemExit("invalid graph: " + "; ".join(errors))
        maps = evaluate_graph(graph)
        name = graph.family
        recipe_targets = dict(graph.params)
        for node in graph.nodes:
            if node.type == "snow":
                recipe_targets["snow_coverage"] = node.params.get("coverage", recipe_targets.get("snow_coverage"))
            elif node.type == "moss":
                recipe_targets["moss_density"] = node.params.get("density", recipe_targets.get("moss_density"))
    else:
        name = args.family
        snow_opacity = args.snow_opacity if args.snow_buildup is None else args.snow_buildup
        if args.family == "stone":
            maps = generate_material(size=args.size, seed=args.seed, tileable=args.tileable,
                                     snow_coverage=args.snow_coverage, snow_opacity=snow_opacity,
                                     moss_density=args.moss_density,
                                     normal_strength=args.normal_strength)
        else:
            maps = generate_family(args.family, size=args.size, seed=args.seed,
                                   tileable=args.tileable,
                                   normal_strength=args.normal_strength)

    paths = export_maps(maps, out, fmt=args.format)
    export_validation = {
        "status": "PASS" if all(path.is_file() for path in paths) else "FAIL",
        "format": args.format, "files": [str(path) for path in paths],
        "gltf": {"status": "NOT RUN"},
    }
    for path in paths:
        print(f"WROTE: {path}")
    if args.gltf:
        gltf_output = export_gltf_material(maps, out, material_name=f"M_{name}", fmt="png")
        print(f"WROTE: {gltf_output}")
    if args.unreal:
        print(export_unreal_sidecar(maps, out, material_name=f"M_{name}", fmt="png"))

    render_report = None
    preview_files = []
    if args.report:
        target_snow = recipe_targets.get("snow_coverage", args.snow_coverage if name == "stone" else None)
        target_moss = recipe_targets.get("moss_density", args.moss_density if name == "stone" else None)
        calibration = calibration_report(maps, target_snow=target_snow, target_moss=target_moss)
        calibration_path = out / "calibration.json"
        calibration_path.write_text(json.dumps(calibration, indent=2))
        print(calibration_path)

    if args.render:
        render_report = render_previews(maps, out, material_name=f"M_{name}")
        preview_files = dict(render_report["previews"])
        print(f"PASS: renderer -> {out / render_report['report']}")
        print(out / render_report["previews"]["sphere"])
        print(out / render_report["previews"]["plane"])

    if args.reference_scenes:
        scenes = render_reference_scenes(out / "reference-scenes", size=args.size,
                                         seed=args.seed, tileable=True)
        scene_path = out / "reference-scenes.json"
        scene_path.write_text(json.dumps(scenes, indent=2, sort_keys=True))
        print(scene_path)

    if args.validate_gltf:
        gltf_path = out / "material.gltf"
        if not gltf_path.is_file():
            raise SystemExit("--validate-gltf requires an existing material.gltf (use --gltf)")
        gltf_report = validate_gltf(gltf_path)
        export_validation["gltf"] = gltf_report
        report_path = out / "gltf-validation.json"
        report_path.write_text(json.dumps(gltf_report, indent=2))
        print(f"{gltf_report['status']}: glTF structure validation -> {report_path} (independent validator: {gltf_report['independent_validator']})")
        if gltf_report["status"] != "PASS":
            raise SystemExit(2)

    if args.validate or args.report:
        validation = validate_material(
            maps, periodic=bool(graph and graph.tileable),
            seed=graph.seed if graph else args.seed, family=name,
            graph_id=graph.output_node if graph else None,
            params=graph.params if graph else {},
            export_validation=export_validation,
            renderer_configuration=render_report or {"status": "NOT RUN"},
            preview_files=preview_files,
        )
        validation_path = out / "material-validation.json"
        validation_path.write_text(json.dumps(validation, indent=2, sort_keys=True))
        print(f"{validation['status']}: material validation -> {validation_path}")
        if validation["status"] != "PASS":
            raise SystemExit(2)

    if args.batch:
        if graph is not None:
            samples = generate_graph_batch(graph, args.batch, args.seed,
                                           output_dir=out / "graph-batch",
                                           fmt=args.format)
            summary = [{"seed": sample["seed"],
                        "status": sample["validation"]["status"],
                        "files": sample.get("files", [])} for sample in samples]
            batch_path = out / "graph-batch.json"
            batch_path.write_text(json.dumps(summary, indent=2))
            print(f"{'PASS' if all(sample['status'] == 'PASS' for sample in summary) else 'FAIL'}: graph batch -> {batch_path}")
            if any(sample["status"] != "PASS" for sample in summary):
                raise SystemExit(2)
        else:
            batch = generate_batch(args.family, args.batch, size=args.size,
                                   batch_seed=args.seed, tileable=args.tileable,
                                   normal_strength=args.normal_strength)
            diversity = material_diversity_report([maps for _, maps in batch])
            batch_path = out / "diversity.json"
            batch_path.write_text(json.dumps(diversity, indent=2))
            print(batch_path)


if __name__ == "__main__":
    main()
