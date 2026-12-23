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


## M15 validation and rendering

M15 adds numerical map reports, graph-semantic batch generation, a deterministic
NumPy PBR *approximation*, and local glTF structure checks. The preview renderer
consumes the generated `MaterialMaps`; it is a diagnostic approximation, not
a physically exact path tracer or a Blender/Unreal import test.

```bash
# Generate maps, validate them, and render sphere/plane previews
python -m marbles_math.cli --family stone --size 256 --seed 42 --out ./out \
  --format png --report --validate --render --gltf --validate-gltf

# Validate and batch-evaluate a graph without replacing its node operations
python -m marbles_math.cli --recipe graph.json --validate-graph --batch 4 \
  --seed 100 --out ./graph-out --render

# Generate the eight standard family sphere/plane reference scenes
python -m marbles_math.cli --family stone --size 256 --out ./out --reference-scenes
```

The bundled PNG reader intentionally supports only 8-bit grayscale/RGB PNG,
non-interlaced, compression/filter method 0, and PNG filter 0. It validates
chunk boundaries, CRCs, dimensions, and bounded decompression. It is not a
general PNG decoder. The local glTF validator checks references and relative
files; the Khronos validator is reported separately as NOT RUN unless invoked
externally. The Unreal JSON remains a descriptor, not a generated `.uasset`.

Material validity is a hard PASS/FAIL gate. Distribution and mean/stddev
statistics are descriptive and are not collapsed into an unexplained quality
score. Periodicity compares opposing boundary values and edge derivatives;
a generator is not made periodic by the validator.


M15 currently exercises the built-in Stone, Wood, Metal, Ceramic, Leather,
Fabric, Snow, and Moss families. Use `--tileable` to request periodic output;
the validator measures the opposing edge values and second-order one-sided
derivatives rather than comparing image averages. The eight reference scenes
share the same renderer defaults, camera, and lighting.

The CI matrix installs the editable package and runs the complete unittest and
CLI integration suite on Python 3.10, 3.11, and 3.12. An external Khronos glTF
validator and DCC-engine import tests remain separate acceptance gates.

The current M15 branch includes explicit graph output-port regression cases and
reports the per-axis seam derivative deltas so a failing tileability claim can
be traced to the specific generated map.

The periodic-noise implementation limits octave frequencies to the available
texel resolution so high-frequency layers do not alias into false seam failures.

The seam report uses six-point one-sided finite-difference estimates on each
spatial axis; inputs smaller than 6x6 are explicitly UNSUPPORTED for this gate.

CI also generates an evidence bundle containing all eight reference scene PNG
pairs, per-family validation reports, a graph batch, a glTF fixture with local
validation, and a SHA-256 manifest; the bundle is uploaded as a workflow artifact.

The M15 seam regressions also cover the vertical-axis value-noise interpolation
path, including a previously reversed interpolation blend that created a
derivative discontinuity despite matching edge texel values.

CLI regression coverage now exercises graph validation/batches, material
validation, glTF checks, sphere/plane rendering, and the eight-family reference
scene command.

Tileable Worley fields apply a periodic-domain binomial smoothing pass to
remove nearest-feature derivative cusps at the wrap boundary while preserving
their procedural cellular character.

Periodic normal maps are smoothed and renormalized on the unique periodic
domain after height-gradient evaluation to maintain stable seam derivatives.

The periodic normal-map filter uses eight binomial passes on the wrapped
unique-domain vector field before final renormalization; this is part of the
reference material-generation contract, not a post-export image edit.

Every material report records export status, renderer configuration, preview
references, and map hashes. Graph-batch sample metadata includes the same
validation and export state.

Graph nodes that support periodic processing inherit the graph's tileable flag
unless the recipe explicitly overrides the node parameter. This keeps graph
batch normal, AO, snow, and moss operations aligned with source-map semantics.

Derivative acceptance records both absolute and relative seam-derivative
differences. A sample passes when either the absolute or relative configured
tolerance is satisfied, preventing high-slope normal channels from being
misclassified solely by their scale.

Normal-map seam derivatives are compared as changes in normalized vector
magnitude, rather than treating RGB channel sign changes as independent scalar
discontinuities.

Normal-map seam derivatives are evaluated as angular change between adjacent
unit vectors, in radians per texel, so the gate reflects PBR normal orientation
rather than raw encoded RGB channel slopes.

The periodic normal generator also symmetrizes the nearest five opposing
normal-vector samples at each tile boundary, making the angular change match
across the seam without flattening the entire edge.

The Fabric family's binary step checker was replaced by a smooth periodic
cosine blend, preserving the warp/weft pattern while removing the tile-edge
roughness, height, and AO derivative discontinuity.

Tileable ambient-occlusion maps are smoothed on the unique wrapped domain
after neighborhood evaluation to remove derivative kinks introduced by the
local occlusion maximum operation.

The periodic regression suite now uses the same fixed seed as the CI evidence
bundle, so reference-scene generation and the test gate exercise identical
material samples.

The CI evidence artifact is generated once on Python 3.11 to avoid duplicating
identical reference renders across the three-version compatibility matrix.


## MARBLEBOUND — 2D game simulation

A browser-playable top-down adventure that uses the eight MARBLES-MATH material families as live world surfaces. See [the game README](game/marblebound/README.md) for setup and controls.

Build its deterministic, seamless material assets from the actual Python generators:

```bash
python -m pip install -e .
python tools/build_marblebound_assets.py --size 256 --seed 410
python -m http.server 8000
```

Open `http://localhost:8000/game/marblebound/`. The game can also run with deterministic fallback surfaces when generated maps have not yet been built.
