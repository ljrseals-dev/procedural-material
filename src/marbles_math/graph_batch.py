"""Graph-semantic deterministic batch generation."""
from __future__ import annotations
import copy
import json
from pathlib import Path
from .graph import MaterialGraph, evaluate_graph
from .generator import MaterialMaps
from .export import export_maps
from .validation import validate_material


def generate_graph_batch(graph: MaterialGraph, count: int, batch_seed: int,
                         output_dir: str | Path | None = None,
                         fmt: str = "png") -> list[dict]:
    if count < 1:
        raise ValueError("count must be >= 1")
    results = []
    root = Path(output_dir) if output_dir is not None else None
    for i in range(count):
        seed = int(batch_seed) + i
        sample = copy.deepcopy(graph)
        sample.seed = seed
        maps: MaterialMaps = evaluate_graph(sample)
        report = validate_material(maps, periodic=sample.tileable, seed=seed,
                                   family=sample.family, graph_id=sample.output_node,
                                   params=sample.params)
        item = {"seed": seed, "graph": sample.to_dict(),
                "validation": report, "maps": maps}
        if root is not None:
            folder = root / f"sample-{i:04d}-seed-{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            paths = export_maps(maps, folder, fmt=fmt)
            item["files"] = [str(x.relative_to(root)) for x in paths]
            report["export_validation"] = {
                "status": "PASS" if all((root / x).is_file() for x in item["files"]) else "FAIL",
                "format": fmt, "files": item["files"],
            }
            metadata = {"seed": seed, "graph": sample.to_dict(), "validation": report, "files": item["files"]}
            (folder / "sample-metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))
        results.append(item)
    return results
