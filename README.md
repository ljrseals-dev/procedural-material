# MARBLES-MATH — Procedural Material Foundation (v0.4.0)

Deterministic, resolution-independent, optionally seamless-tileable mathematical
foundation for stylized procedural PBR materials. **NumPy only.**

## Milestones M0–M14

| Range | Capability |
|-------|------------|
| M0–M4 | Scaffold, resolution independence, tiling, params, metrics |
| M5–M10 | Periodic gradients, 8 families, full PBR, recipes, PNG/glTF, hashing |
| M11 | Periodic metal, schema-valid glTF + ORM pack, export fidelity, CLI routing |
| M12 | Real typed material graph (ports, edges, validation, topo eval) |
| M13 | PBR validation matrix, exact periodic seams, normal convention |
| M14 | Engine integration: PNG reader, glTF 2.0, Unreal sidecar with SHA-256 |

## Quick start

```bash
python -m pip install -e .
python -m marbles_math.cli --family metal --size 256 --seed 42   --out ./out --format png --gltf --unreal
python -m unittest discover -s tests -v
```

## Invariants

Determinism · bounds [0,1] · resolution independence · opt-in seamless tiling ·
no global RNG · no new third-party deps · validated public params.
