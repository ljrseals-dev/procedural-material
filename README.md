# MARBLES-MATH — Procedural Material Foundation (v0.3.0)

Deterministic, resolution-independent, optionally seamless-tileable mathematical
foundation for stylized procedural PBR materials. **NumPy only.**

## Milestones M0–M10

| M | Capability |
|---|------------|
| M0–M4 | Scaffold, resolution independence, tiling, param semantics, metrics |
| M5 | Periodic gradients, slope_floor=0 snow gating, coverage calibration |
| M6 | 8 families: stone, wood, metal, ceramic, leather, fabric, snow, moss |
| M7 | Full PBR: metallic + ambient_occlusion |
| M8 | JSON material recipes (node graph + topo eval) |
| M9 | PNG (stdlib zlib), glTF material stub, Unreal JSON sidecar |
| M10 | Batch generator, SHA-256 visual hashes, family-aware diversity |

## Quick start

```bash
python -m pip install -e .
python -m marbles_math.cli --family wood --size 256 --seed 42 --out ./out --format png --gltf --unreal
python -m unittest discover -s tests -v
```

## Invariants

Determinism · bounds [0,1] · resolution independence · opt-in seamless tiling ·
no global RNG · no new third-party deps · validated public params.
