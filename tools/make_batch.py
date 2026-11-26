#!/usr/bin/env python3
"""Local test: build a validator-style input folder from practice-style items (ITEM/input.mp4 + ITEM/task.json): each input copied as
OUT/<sha256> with the hidden task file OUT/.vidaio-next-upscale-task-<sha256>; the name -> item map goes NEXT to OUT (OUT.map.json).
usage: python make_batch.py OUT_DIR ITEM_DIR [ITEM_DIR ...]"""
import hashlib, json, shutil, sys
from pathlib import Path
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); m = {}
for d in map(Path, sys.argv[2:]):
    h = hashlib.sha256((d / "input.mp4").read_bytes()).hexdigest(); shutil.copyfile(d / "input.mp4", out / h)
    (out / f".vidaio-next-upscale-task-{h}").write_text((d / "task.json").read_text()); m[h] = str(d)
Path(str(out) + ".map.json").write_text(json.dumps(m, indent=1)); print(len(m), "items in", out)
