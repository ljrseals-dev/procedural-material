#!/usr/bin/env python3
"""Build deterministic MARBLEBOUND textures directly from marbles_math."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from marbles_math import FAMILIES, generate_family
from marbles_math.export import export_maps

def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",default="game/marblebound/assets/materials")
    parser.add_argument("--size",type=int,default=256)
    parser.add_argument("--seed",type=int,default=410)
    args=parser.parse_args()
    if args.size < 16: parser.error("--size must be >= 16")
    root=Path(args.out); root.mkdir(parents=True,exist_ok=True)
    manifest={"generator":"marbles_math","version":"0.4.0","seed":args.seed,
              "size":args.size,"tileable":True,"families":{}}
    for index,name in enumerate(sorted(FAMILIES)):
        target=root/name; target.mkdir(parents=True,exist_ok=True)
        maps=generate_family(name,size=args.size,seed=args.seed+index*101,tileable=True)
        paths=export_maps(maps,target,fmt="png")
        manifest["families"][name]={
            "seed":args.seed+index*101,
            "maps":{p.stem:{"file":p.name,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()}
                    for p in sorted(paths)}
        }
        print(f"PASS {name}: {len(paths)} maps -> {target}")
    output=root/"manifest.json"
    output.write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\\n",encoding="utf-8")
    print(f"PASS manifest -> {output}")
    return 0
if __name__=="__main__": raise SystemExit(main())
