# MARBLES-MATH — Procedural Material Foundation (v0.2.0)

Deterministic, resolution-independent, optionally seamless-tileable mathematical foundation for stylized, hand-painted-inspired procedural PBR materials.

**NumPy only. No external image libraries. Python 3.10+.**

This is the standalone `marbles_math` package implementing milestones M0–M4:

| Milestone | Capability |
|-----------|------------|
| M0 | Scaffold, CLI, export, core generation |
| M1 | Resolution independence (gradients normalized by `size-1`, `texel_size`) |
| M2 | Seamless tiling (`tileable=True` through noise → generator) |
| M3 | Parameter semantics (`snow_opacity`, `normal_strength`, full CLI validation) |
| M4 | Metrics + calibration (histogram/structure/FFT diversity, `--report`) |

## Invariants

1. **Determinism** — same `(size, seed, params)` → bit-identical outputs  
2. **Bounds** — every output array is finite and clipped to `[0, 1]`  
3. **Resolution independence** — mask/normal parameters are dimensionless  
4. **Seamless tiling** — with `tileable=True`, fields wrap in x and y  
5. **Layering** — noise → effects → generator → export (no upward imports)  
6. **No global RNG** — only `np.random.default_rng(seed)`  
7. **Validated public params** — invalid input raises `ValueError`

## Quick start

```bash
python -m pip install -e .

# Generate maps
python -m marbles_math.cli --out ./material-output --size 256 --seed 42

# Tiling + calibration + diversity report
python -m marbles_math.cli --out ./material-output \
    --size 256 --seed 42 --tileable --report --diversity-seeds 8

# Full test suite
python -m unittest discover -s tests -v
```

Outputs: `albedo.ppm`, `normal.ppm`, `roughness.pgm`, `height.pgm`, `snow-mask.pgm`, `moss-mask.pgm` (and optional JSON reports).

## Package layout

```
src/marbles_math/
  __init__.py      public exports, __version__
  noise.py         value_noise, fractal_noise (tileable option)
  effects.py       smoothstep, surface_slope, snow_mask, moss_mask,
                   normal_map, blend
  generator.py     MaterialMaps, generate_material
  export.py        write_pgm/ppm, read_pgm/ppm, export_maps
  cli.py           marbles-math-generate entrypoint
  metrics.py       diversity + calibration metrics
tests/
  test_noise.py
  test_effects.py
  test_generator.py
  test_export.py
  test_metrics.py
```

## Behaviour notes (0.2.0)

- `surface_slope` / `normal_map` normalize gradients by `(size-1)` (resolution-independent).
- `snow_buildup` renamed to `snow_opacity`; CLI still accepts `--snow-buildup` as deprecated alias.
- `snow_coverage=0` yields exactly zero snow.
- `normal_strength` is a first-class parameter.
- `tileable=True` is opt-in (default `False` preserves non-tiling behaviour).

## License

MIT — see LICENSE.
