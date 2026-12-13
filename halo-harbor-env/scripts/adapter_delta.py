"""How far did a LoRA adapter move? (B starts at zero, so the update dW = (alpha/r) * B @ A is all learned.)

    python scripts/adapter_delta.py data/adapters/run2 data/train/run3_ckpt10 [more adapter dirs ...]

Each argument is a folder with adapter_config.json + adapter_model.safetensors. Prints, per projection type,
the mean Frobenius norm of dW and the largest single-weight change; the first folder is the reference for the
"x reference" ratio. Pure numpy (reads safetensors directly), no torch needed.
"""
from __future__ import annotations

import json
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def _load(path: Path) -> dict[str, np.ndarray]:
    raw = path.read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + n])
    base, out = 8 + n, {}
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        s, e = meta["data_offsets"]
        buf = raw[base + s:base + e]
        if meta["dtype"] == "BF16":
            arr = (np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif meta["dtype"] == "F32":
            arr = np.frombuffer(buf, dtype=np.float32)
        elif meta["dtype"] == "F16":
            arr = np.frombuffer(buf, dtype=np.float16).astype(np.float32)
        else:
            raise ValueError(f"unsupported dtype {meta['dtype']} in {key}")
        out[key] = arr.reshape(meta["shape"])
    return out


def delta_stats(folder: str | Path) -> dict[str, dict[str, float]]:
    folder = Path(folder)
    cfg = json.loads((folder / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    pairs: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    for key, arr in _load(folder / "adapter_model.safetensors").items():
        m = re.match(r"(.*)\.lora_([AB])(?:\.default)?\.weight$", key)
        if m:
            pairs[m.group(1)][m.group(2)] = arr
    per: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for name, d in pairs.items():
        if "A" in d and "B" in d:
            dw = scale * (d["B"] @ d["A"])
            per[name.split(".")[-1]].append((float(np.linalg.norm(dw)), float(np.abs(dw).max())))
    out = {p: {"fro_mean": float(np.mean([a for a, _ in v])), "max_abs": float(max(b for _, b in v)), "n": len(v)}
           for p, v in per.items()}
    allv = [a for v in per.values() for a, _ in v]
    out["ALL"] = {"fro_mean": float(np.mean(allv)), "max_abs": float(max(b for v in per.values() for _, b in v)),
                  "n": len(allv)}
    return out


def main(folders: list[str]) -> None:
    stats = {f: delta_stats(f) for f in folders}
    ref = stats[folders[0]]["ALL"]["fro_mean"]
    for f, st in stats.items():
        print(f"== {f}  (mean ||dW||_F {st['ALL']['fro_mean']:.4g} = {st['ALL']['fro_mean'] / ref:.1f}x reference, "
              f"max |dW| {st['ALL']['max_abs']:.2e}, {st['ALL']['n']} matrices)")
        for p, s in sorted(st.items()):
            if p != "ALL":
                print(f"   {p:10s} ||dW||_F {s['fro_mean']:.4g}   max|dW| {s['max_abs']:.2e}   n={s['n']}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
