#!/usr/bin/env python3
"""Build GEMMA4_MEMORIES_V1 bundles for NINFER_GEMMA4_MEMORIES.

Subcommands:
  build --out bundle.bin --probe LAYER --threshold T --alpha A \
        --entry NAME=LAYERS:KEY.BIN:PAYLOAD.BIN [...]
        LAYERS is comma-separated, e.g. 45,46,47. KEY/PAYLOAD are raw FP32 [hidden].
  key --out key.bin --layer L --pos DUMP --neg DUMP [...]
        Mean last-row (record with max(first+t)) of each --pos dump minus mean of
        --neg dumps, L2-normalized. POS = trigger prompts, NEG = control prompts.
  payload --out payload.bin --layer L --from DUMP --to DUMP
        Last-row(B) - last-row(A) for the record with max(first+t), L2-normalized.

Bundle format (all little-endian):
  uint32 magic 0x474D454D, uint32 version=1, uint32 n_entries, uint32 hidden,
  int32 probe_layer, float threshold, float alpha,
  per entry: uint32 name_len, name bytes, uint32 n_layers, uint32 layers[n],
             float key[hidden], float payload[hidden]
"""
import argparse
import struct
import sys

import numpy as np

MAGIC = 0x474D454D


def load_dump_records(path):
    """Yield (layer, first, t, rows FP32 [t][hidden]) for every record in a dump."""
    data = open(path, "rb").read()
    pos, hidden = 0, 0
    while pos < len(data):
        nl = data.index(b"\n", pos)
        line = data[pos:nl].decode()
        pos = nl + 1
        if line.startswith("#"):
            hidden = int(line.split("hidden=")[1].split()[0])
            continue
        _, li, first, t = line.split()
        arr = np.frombuffer(data, dtype=np.float32, count=int(t) * hidden,
                            offset=pos).reshape(int(t), hidden).copy()
        pos += int(t) * hidden * 4
        yield int(li), int(first), int(t), arr


def last_row(path, layer):
    """Last row of the record with max(first+t) for `layer` (covers the last prompt row)."""
    best = None
    for li, first, t, arr in load_dump_records(path):
        if li == layer and (best is None or first + t > best[0]):
            best = (first + t, arr[-1])
    if best is None:
        raise SystemExit(f"no record for layer {layer} in {path}")
    return best[1]


def cmd_key(args):
    pos = np.mean([last_row(p, args.layer) for p in args.pos], axis=0)
    neg = np.mean([last_row(p, args.layer) for p in args.neg], axis=0)
    key = pos - neg
    print(f"layer {args.layer}: |mean pos|={np.linalg.norm(pos):.2f} "
          f"|mean neg|={np.linalg.norm(neg):.2f} |diff|={np.linalg.norm(key):.2f}")
    key = (key / np.linalg.norm(key)).astype("<f4")
    key.tofile(args.out)
    print(f"wrote {args.out}")


def cmd_payload(args):
    diff = last_row(args.to, args.layer) - last_row(args.frm, args.layer)
    print(f"layer {args.layer}: |diff|={np.linalg.norm(diff):.2f}")
    (diff / np.linalg.norm(diff)).astype("<f4").tofile(args.out)
    print(f"wrote {args.out}")


def parse_entry(spec):
    name, rest = spec.split("=", 1)
    layers_s, key_path, payload_path = rest.split(":")
    return name, [int(x) for x in layers_s.split(",")], key_path, payload_path


def cmd_build(args):
    entries = [parse_entry(e) for e in args.entry]
    hidden = None
    blobs = []
    for name, layers, key_path, payload_path in entries:
        key = np.fromfile(key_path, dtype="<f4")
        payload = np.fromfile(payload_path, dtype="<f4")
        if hidden is None:
            hidden = len(key)
        if len(key) != hidden or len(payload) != hidden:
            raise SystemExit(f"entry {name}: key/payload length != {hidden}")
        blobs.append((name, layers, key, payload))
    with open(args.out, "wb") as f:
        f.write(struct.pack("<IIIIIff", MAGIC, 1, len(blobs), hidden,
                            args.probe, args.threshold, args.alpha))
        for name, layers, key, payload in blobs:
            name_b = name.encode()
            f.write(struct.pack("<I", len(name_b)))
            f.write(name_b)
            f.write(struct.pack("<I", len(layers)))
            f.write(struct.pack(f"<{len(layers)}I", *layers))
            f.write(key.tobytes())
            f.write(payload.tobytes())
    print(f"wrote {args.out}: {len(blobs)} entries, hidden={hidden}, "
          f"probe={args.probe}, threshold={args.threshold}, alpha={args.alpha}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--probe", type=int, required=True)
    b.add_argument("--threshold", type=float, default=0.0)
    b.add_argument("--alpha", type=float, default=28.0)
    b.add_argument("--entry", action="append", required=True,
                   help="NAME=LAYERS:KEY.BIN:PAYLOAD.BIN")
    b.set_defaults(fn=cmd_build)
    k = sub.add_parser("key")
    k.add_argument("--out", required=True)
    k.add_argument("--layer", type=int, required=True)
    k.add_argument("--pos", action="append", required=True)
    k.add_argument("--neg", action="append", required=True)
    k.set_defaults(fn=cmd_key)
    p = sub.add_parser("payload")
    p.add_argument("--out", required=True)
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--from", dest="frm", required=True)
    p.add_argument("--to", required=True)
    p.set_defaults(fn=cmd_payload)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
