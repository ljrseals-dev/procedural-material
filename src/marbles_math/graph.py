"""Typed material graph: nodes with named ports, edges, cycle detection,
deterministic topological evaluation, JSON round-trip.

A graph is immutable once evaluated; evaluation is pure.
"""
from __future__ import annotations
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable
import numpy as np
from .generator import MaterialMaps
from .families import generate_family, FAMILIES
from .effects import snow_mask, moss_mask, normal_map
from .generator import ambient_occlusion_from_height


# ---------- Node type system ----------

@dataclass(frozen=True)
class NodeType:
    name: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    fn: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]
    description: str = ""


@dataclass
class GraphNode:
    id: str
    type: str
    params: dict[str, Any] = field(default_factory=dict)
    input_edges: dict[str, str] = field(default_factory=dict)  # port -> "src_id.src_port"

    def to_dict(self) -> dict:
        return {"id": self.id, "type": self.type, "params": self.params,
                "input_edges": self.input_edges}

    @classmethod
    def from_dict(cls, d: dict) -> "GraphNode":
        unknown = set(d) - {"id", "type", "params", "input_edges"}
        if unknown:
            raise ValueError(f"unknown GraphNode fields: {sorted(unknown)}")
        return cls(id=str(d["id"]), type=str(d["type"]),
                   params=dict(d.get("params", {})),
                   input_edges=dict(d.get("input_edges", {})))


@dataclass
class MaterialGraph:
    family: str = "stone"
    size: int = 256
    seed: int = 42
    tileable: bool = False
    texel_size: float | None = None
    params: dict[str, Any] = field(default_factory=dict)
    nodes: list[GraphNode] = field(default_factory=list)
    output_node: str | None = None

    def to_dict(self) -> dict:
        return {
            "family": self.family, "size": self.size, "seed": self.seed,
            "tileable": self.tileable, "texel_size": self.texel_size,
            "params": self.params,
            "nodes": [n.to_dict() for n in self.nodes],
            "output_node": self.output_node,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "MaterialGraph":
        data = json.loads(text)
        allowed = {"family", "size", "seed", "tileable", "texel_size",
                   "params", "nodes", "output_node"}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"unknown MaterialGraph fields: {sorted(unknown)}")
        nodes = [GraphNode.from_dict(n) for n in data.get("nodes", [])]
        return cls(family=data.get("family", "stone"),
                   size=int(data.get("size", 256)),
                   seed=int(data.get("seed", 42)),
                   tileable=bool(data.get("tileable", False)),
                   texel_size=data.get("texel_size"),
                   params=dict(data.get("params", {})),
                   nodes=nodes,
                   output_node=data.get("output_node"))

    # Backward-compat: accept legacy 0.3 recipe with `layers`.
    @classmethod
    def from_legacy(cls, data: dict) -> "MaterialGraph":
        nodes: list[GraphNode] = [
            GraphNode(id="source", type="source", params={}, input_edges={}),
        ]
        prev = "source"
        for i, layer in enumerate(data.get("layers", [])):
            nid = f"n{i}"
            nodes.append(GraphNode(id=nid, type=layer["node"],
                                   params=dict(layer.get("params", {})),
                                   input_edges={"maps": prev}))
            prev = nid
        return cls(family=data.get("name", "stone"),
                   size=int(data.get("size", 256)),
                   seed=int(data.get("seed", 42)),
                   tileable=bool(data.get("tileable", False)),
                   texel_size=data.get("texel_size"),
                   params=dict(data.get("params", {})),
                   nodes=nodes, output_node=prev)


# ---------- Built-in node types ----------

def _source_eval(params: dict, ctx: dict) -> dict:
    family = params.get("family", "stone")
    maps = generate_family(family, size=ctx["size"], seed=ctx["seed"],
                           tileable=ctx["tileable"],
                           texel_size=ctx["texel_size"],
                           **params.get("params", {}))
    return {"maps": maps}


def _snow_eval(inputs: dict, params: dict) -> dict:
    maps: MaterialMaps = inputs["maps"]
    coverage = float(params.get("coverage", 0.6))
    opacity = float(params.get("opacity", 0.8))
    color = np.array(params.get("color", [0.83, 0.88, 0.94]), dtype=np.float64)
    snow = snow_mask(maps.height, coverage=coverage,
                     texel_size=params.get("texel_size"),
                     periodic=params.get("periodic", False))
    alpha = np.clip(snow * opacity, 0.0, 1.0)
    albedo = np.clip(maps.albedo * (1 - alpha[..., None]) +
                     color[None, None, :] * alpha[..., None], 0.0, 1.0)
    roughness = np.clip(maps.roughness + 0.08 * snow, 0.0, 1.0)
    return {"maps": MaterialMaps(albedo, maps.normal, roughness, maps.height,
                                 np.clip(maps.snow + snow, 0.0, 1.0), maps.moss,
                                 metallic=maps.metallic,
                                 ambient_occlusion=maps.ambient_occlusion)}


def _moss_eval(inputs: dict, params: dict) -> dict:
    maps: MaterialMaps = inputs["maps"]
    density = float(params.get("density", 0.4))
    color = np.array(params.get("color", [0.19, 0.31, 0.16]), dtype=np.float64)
    field = maps.albedo.mean(axis=-1)
    moss = moss_mask(maps.height, field, density=density,
                     texel_size=params.get("texel_size"),
                     periodic=params.get("periodic", False))
    albedo = np.clip(maps.albedo * (1 - moss[..., None]) +
                     color[None, None, :] * moss[..., None], 0.0, 1.0)
    roughness = np.clip(maps.roughness + 0.1 * moss, 0.0, 1.0)
    return {"maps": MaterialMaps(albedo, maps.normal, roughness, maps.height,
                                 maps.snow, np.clip(maps.moss + moss, 0.0, 1.0),
                                 metallic=maps.metallic,
                                 ambient_occlusion=maps.ambient_occlusion)}


def _normal_eval(inputs: dict, params: dict) -> dict:
    maps: MaterialMaps = inputs["maps"]
    normals = normal_map(maps.height,
                         strength=float(params.get("strength", 5.0)),
                         texel_size=params.get("texel_size"),
                         periodic=params.get("periodic", False),
                         green_flip=bool(params.get("green_flip", False)))
    return {"maps": MaterialMaps(maps.albedo, normals, maps.roughness, maps.height,
                                 maps.snow, maps.moss, metallic=maps.metallic,
                                 ambient_occlusion=maps.ambient_occlusion)}


def _ao_eval(inputs: dict, params: dict) -> dict:
    maps: MaterialMaps = inputs["maps"]
    ao = ambient_occlusion_from_height(maps.height,
                                       radius=int(params.get("radius", 4)),
                                       strength=float(params.get("strength", 1.5)),
                                       periodic=bool(params.get("periodic", False)))
    return {"maps": MaterialMaps(maps.albedo, maps.normal, maps.roughness, maps.height,
                                 maps.snow, maps.moss, metallic=maps.metallic,
                                 ambient_occlusion=ao)}


NODE_REGISTRY: dict[str, NodeType] = {
    "source": NodeType("source", inputs=(), outputs=("maps",), fn=_source_eval,
                       description="Material family source node."),
    "snow": NodeType("snow", inputs=("maps",), outputs=("maps",), fn=_snow_eval,
                     description="Add snow overlay."),
    "moss": NodeType("moss", inputs=("maps",), outputs=("maps",), fn=_moss_eval,
                     description="Add moss overlay."),
    "normal": NodeType("normal", inputs=("maps",), outputs=("maps",), fn=_normal_eval,
                       description="Recompute normal map from height."),
    "ao": NodeType("ao", inputs=("maps",), outputs=("maps",), fn=_ao_eval,
                   description="Recompute ambient occlusion from height."),
}


def register_node(nt: NodeType) -> None:
    if nt.name in NODE_REGISTRY:
        raise ValueError(f"node type {nt.name!r} already registered")
    NODE_REGISTRY[nt.name] = nt


# ---------- Validation + evaluation ----------

def validate_graph(g: MaterialGraph) -> list[str]:
    """Return list of error strings. Empty list means valid."""
    errors: list[str] = []
    if g.family not in FAMILIES:
        errors.append(f"unknown family {g.family!r}")
    if g.size < 16:
        errors.append("size must be >= 16")
    if g.texel_size is not None and g.texel_size <= 0:
        errors.append("texel_size must be positive or None")

    ids = [n.id for n in g.nodes]
    if len(ids) != len(set(ids)):
        errors.append("duplicate node ids")
    id_set = set(ids)

    for n in g.nodes:
        nt = NODE_REGISTRY.get(n.type)
        if nt is None:
            errors.append(f"node {n.id!r}: unknown type {n.type!r}")
            continue
        for port in n.input_edges:
            if port not in nt.inputs:
                errors.append(f"node {n.id!r}: unknown input port {port!r}")
        for port in nt.inputs:
            if port not in n.input_edges:
                errors.append(f"node {n.id!r}: missing input port {port!r}")
        for port, ref in n.input_edges.items():
            if "." in ref:
                src_id, src_port = ref.split(".", 1)
            else:
                src_id, src_port = ref, "maps"
            if src_id not in id_set and n.type != "source":
                errors.append(f"node {n.id!r}: edge from unknown node {src_id!r}")
                continue
            if src_id in id_set:
                src_node = next(x for x in g.nodes if x.id == src_id)
                src_nt = NODE_REGISTRY.get(src_node.type)
                if src_nt is not None and src_port not in src_nt.outputs:
                    errors.append(f"node {n.id!r}: edge port {src_port!r} not on {src_id!r}")

    # Cycle detection via Kahn.
    indeg = {n.id: 0 for n in g.nodes}
    adj: dict[str, list[str]] = {n.id: [] for n in g.nodes}
    for n in g.nodes:
        for ref in n.input_edges.values():
            src_id = ref.split(".", 1)[0] if "." in ref else ref
            if src_id in indeg:
                indeg[n.id] += 1
                adj[src_id].append(n.id)
    queue = [i for i, d in indeg.items() if d == 0]
    seen = 0
    while queue:
        cur = queue.pop(0); seen += 1
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)
    if seen != len(g.nodes):
        errors.append("graph contains a cycle")

    if g.output_node is None:
        errors.append("output_node must select a node that exposes the required 'maps' output")
    elif g.output_node not in id_set:
        errors.append(f"output_node {g.output_node!r} not in nodes")
    else:
        selected = next(n for n in g.nodes if n.id == g.output_node)
        selected_type = NODE_REGISTRY.get(selected.type)
        if selected_type is None:
            errors.append(f"output node {selected.id!r} has unknown type {selected.type!r}; expected output 'maps'; available outputs: []")
        elif "maps" not in selected_type.outputs:
            errors.append(
                f"output node {selected.id!r} (type {selected.type!r}) "
                f"does not expose expected output 'maps'; available outputs: "
                f"{list(selected_type.outputs)!r}"
            )
        # Every declared node must contribute to the selected output. This
        # catches accidental orphaned operations instead of silently ignoring them.
        else:
            ancestors = set()
            pending = [selected.id]
            by_id = {n.id: n for n in g.nodes}
            while pending:
                current = pending.pop()
                if current in ancestors:
                    continue
                ancestors.add(current)
                node = by_id.get(current)
                if node is not None:
                    for ref in node.input_edges.values():
                        source = ref.split(".", 1)[0]
                        if source in id_set:
                            pending.append(source)
            orphaned = sorted(id_set - ancestors)
            if orphaned:
                errors.append(f"nodes disconnected from output {g.output_node!r}: {orphaned}")

    return errors


def _topo_order(g: MaterialGraph) -> list[GraphNode]:
    by_id = {n.id: n for n in g.nodes}
    indeg = {n.id: 0 for n in g.nodes}
    adj: dict[str, list[str]] = {n.id: [] for n in g.nodes}
    for n in g.nodes:
        for ref in n.input_edges.values():
            src_id = ref.split(".", 1)[0] if "." in ref else ref
            if src_id in indeg:
                indeg[n.id] += 1
                adj[src_id].append(n.id)
    ready = sorted([i for i, d in indeg.items() if d == 0])
    order: list[GraphNode] = []
    while ready:
        cur = ready.pop(0)
        order.append(by_id[cur])
        for nxt in sorted(adj[cur]):
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
                ready.sort()
    if len(order) != len(g.nodes):
        raise ValueError("graph contains a cycle")
    return order


def evaluate_graph(g: MaterialGraph) -> MaterialMaps:
    errors = validate_graph(g)
    if errors:
        raise ValueError("invalid graph: " + "; ".join(errors))
    ctx = {"size": g.size, "seed": g.seed, "tileable": g.tileable,
           "texel_size": g.texel_size}
    values: dict[str, dict[str, Any]] = {}
    for n in _topo_order(g):
        nt = NODE_REGISTRY[n.type]
        if n.type == "source":
            inputs: dict[str, Any] = {}
        else:
            inputs = {}
            for port, ref in n.input_edges.items():
                if "." in ref:
                    src_id, src_port = ref.split(".", 1)
                else:
                    src_id, src_port = ref, "maps"
                src_val = values.get(src_id)
                if src_val is None or src_port not in src_val:
                    raise ValueError(f"node {n.id!r}: input {port!r} "
                                     f"references missing {ref!r}")
                inputs[port] = src_val[src_port]
        params = dict(n.params)
        params.setdefault("texel_size", g.texel_size)
        if n.type == "source":
            src_params = {"family": g.family, "params": g.params}
            result = nt.fn(src_params, ctx)
        else:
            if n.type in ("snow", "moss", "normal", "ao"):
                params.setdefault("periodic", g.tileable)
            result = nt.fn(inputs, params)
        if not isinstance(result, dict):
            raise TypeError(
                f"node {n.id!r} (type {n.type!r}) evaluator must return a dict "
                f"for declared outputs {list(nt.outputs)!r}"
            )
        missing_outputs = [port for port in nt.outputs if port not in result]
        if missing_outputs:
            raise ValueError(
                f"node {n.id!r} (type {n.type!r}) failed its output contract; "
                f"missing declared outputs {missing_outputs!r}; "
                f"available outputs: {sorted(result)!r}"
            )
        values[n.id] = result

    selected_values = values[g.output_node]
    if "maps" not in selected_values:
        selected = next(n for n in g.nodes if n.id == g.output_node)
        available = sorted(selected_values)
        raise ValueError(
            f"output node {selected.id!r} (type {selected.type!r}) "
            f"did not return required output 'maps'; available outputs: {available!r}"
        )
    return selected_values["maps"]


def save_graph(g: MaterialGraph, path: str | Path) -> Path:
    errors = validate_graph(g)
    if errors:
        raise ValueError("cannot save invalid graph: " + "; ".join(errors))
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(g.to_json())
    return p


def load_graph(path: str | Path) -> MaterialGraph:
    text = Path(path).read_text()
    data = json.loads(text)
    if "layers" in data and "nodes" not in data:
        return MaterialGraph.from_legacy(data)
    return MaterialGraph.from_json(text)
