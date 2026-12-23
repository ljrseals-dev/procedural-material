# MARBLEBOUND — Realms of Matter

A browser-playable top-down 2D action-adventure simulation powered by the repository's actual `marbles_math` material generators.

## Build the game materials

From the repository root:

```bash
python -m pip install -e .
python tools/build_marblebound_assets.py --size 256 --seed 410
```

This generates seamless albedo, normal, roughness, height, snow, moss, metallic and AO/ORM maps where available for all eight built-in families. The manifest records the deterministic seed and SHA-256 of every exported map.

## Run

Serve the repository root (do not open the HTML as a file URL, because browsers may block local asset fetches):

```bash
python -m http.server 8000
```

Open `http://localhost:8000/game/marblebound/`.

## Controls

- WASD / arrow keys: move
- Space: melee strike
- E: interact with the world heart
- P / Pause: pause
- Touch controls appear on narrow screens

## Material-to-world mapping

Stone forms paths and walls; wood forms bridges and structures; metal marks relics and mechanisms; ceramic forms the sanctuary; leather and fabric are used for props; snow and moss define biome surfaces. If generated assets are missing, the simulation uses deterministic canvas fallback textures and reports that state in the HUD.

## Scope and evidence

This is a 2D canvas game simulation. It uses generated albedo maps as live surface patterns and normal/roughness/height maps remain available as companion PBR data for future lighting and engine integrations. It is not a 3D renderer and does not claim physically based normal-map lighting in the 2D canvas path.
