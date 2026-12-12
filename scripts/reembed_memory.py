#!/usr/bin/env python3
"""
Re-embed the memory store after the embedding setup changed (0.2 moved from mean to last-token pooling).

    python scripts/reembed_memory.py              stop the memory daemon first
    python scripts/reembed_memory.py --dry-run    embed everything and compare with the stored vectors, write nothing

The store is rewritten in place; the old file stays next to it as memory_autosave.json.bak-<time>.
"""

import argparse
import json
import os
import shutil
import socket
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from tools.memory.qwen_client import EMBED_DIM, embed_long_text  # noqa: E402


def daemon_up(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        return s.connect_ex(("127.0.0.1", port)) == 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", type=Path,
                    default=Path(os.environ.get("MEMORY_AUTO_SAVE_PATH", str(REPO / "data" / "memory_autosave.json"))),
                    help="memory store file (default: MEMORY_AUTO_SAVE_PATH or data/memory_autosave.json)")
    ap.add_argument("--dry-run", action="store_true", help="embed and compare, write nothing")
    args = ap.parse_args()
    port = int(os.environ.get("MEMORY_SERVICE_PORT", "8767"))

    if not args.store.exists():
        print(f"{args.store} does not exist; nothing to re-embed")
        return 0
    if not args.dry_run and daemon_up(port):
        print(f"the memory daemon is listening on port {port}; stop it first, it would overwrite the result")
        return 1

    data = json.loads(args.store.read_text(encoding="utf-8"))
    keys = [k for k, v in data.items() if isinstance(v, dict) and "text" in v]
    print(f"{len(data)} entries, {len(keys)} with text")
    vectors, agreement = {}, []
    started = time.monotonic()
    for n, key in enumerate(keys, 1):
        vec = np.asarray(embed_long_text(str(data[key].get("text") or "")), dtype=np.float32)
        if vec.shape != (EMBED_DIM,) or not np.isfinite(vec).all():
            print(f"{key}: the server returned an unusable vector; nothing written")
            return 1
        old = data[key].get("embedding")
        if isinstance(old, list) and len(old) == EMBED_DIM:
            old = np.asarray(old, dtype=np.float32)
            agreement.append(float(vec @ old) / (float(np.linalg.norm(vec) * np.linalg.norm(old)) or 1.0))
        vectors[key] = vec.tolist()
        if n % 100 == 0:
            print(f"  {n} of {len(keys)} ({n / (time.monotonic() - started):.1f} per second)", flush=True)
    if agreement:
        print(f"new against stored vectors: median cosine {float(np.median(agreement)):.3f} "
              "(close to 1.0 means the store was already current)")
    if args.dry_run:
        return 0

    if daemon_up(port):
        print(f"the memory daemon came up on port {port} during the run; nothing written")
        return 1
    for key, vec in vectors.items():
        data[key]["embedding"] = vec
    tmp = args.store.with_name(args.store.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    backup = args.store.with_name(f"{args.store.name}.bak-{time.strftime('%Y%m%d-%H%M%S')}")
    shutil.copy2(args.store, backup)
    os.replace(tmp, args.store)
    print(f"{len(vectors)} entries re-embedded in {args.store} (previous file: {backup.name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
