"""Generate reproducible M15 evidence outputs for CI artifact upload."""
from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path

from marbles_math.families import FAMILIES, generate_family
from marbles_math.validation import validate_material
from marbles_math.renderer import render_previews
from marbles_math.export import export_maps, export_gltf_material
from marbles_math.gltf_validation import validate_gltf
from marbles_math.graph import MaterialGraph, GraphNode
from marbles_math.graph_batch import generate_graph_batch


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "m15-artifacts")
    root.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, str] = {}
    for family in sorted(FAMILIES):
        maps = generate_family(family, size=128, seed=42, tileable=True)
        folder = root / "reference-scenes" / family
        folder.mkdir(parents=True, exist_ok=True)
        paths = export_maps(maps, folder, fmt="png")
        render_report = render_previews(maps, folder, material_name=family, size=256)
        gltf_report = {"status": "NOT RUN"}
        if family == "stone":
            gltf = export_gltf_material(maps, folder, material_name="M_Stone", fmt="png")
            gltf_report = validate_gltf(gltf)
            (folder / "gltf-validation.json").write_text(json.dumps(gltf_report, indent=2, sort_keys=True))
            if gltf_report["status"] != "PASS":
                raise SystemExit(f"stone glTF validation failed: {gltf_report['errors']}")
        report = validate_material(
            maps, periodic=True, seed=42, family=family,
            export_validation={"status": "PASS" if all(p.is_file() for p in paths) else "FAIL",
                               "format": "png", "files": [p.name for p in paths],
                               "gltf": gltf_report},
            renderer_configuration=render_report,
            preview_files=render_report["previews"],
        )
        if report["status"] != "PASS":
            raise SystemExit(f"{family} validation failed: {report['hard_failures']}")
        (folder / "material-validation.json").write_text(json.dumps(report, indent=2, sort_keys=True))
        (folder / "render-index.json").write_text(json.dumps(render_report, indent=2, sort_keys=True))

    graph = MaterialGraph(
        family="stone", size=64, seed=42, tileable=True,
        nodes=[
            GraphNode(id="source", type="source"),
            GraphNode(id="normal", type="normal", params={"strength": 2.0},
                      input_edges={"maps": "source"}),
        ],
        output_node="normal",
    )
    (root / "graph-batch").mkdir(parents=True, exist_ok=True)
    (root / "graph-batch" / "graph.json").write_text(graph.to_json())
    samples = generate_graph_batch(graph, 3, 100, output_dir=root / "graph-batch", fmt="png")
    summary = [{"seed": sample["seed"], "status": sample["validation"]["status"],
                "files": sample.get("files", [])} for sample in samples]
    (root / "graph-batch" / "batch-summary.json").write_text(json.dumps(summary, indent=2))
    if any(sample["status"] != "PASS" for sample in summary):
        raise SystemExit("one or more graph batch samples failed validation")

    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS.json":
            manifest[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (root / "SHA256SUMS.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
