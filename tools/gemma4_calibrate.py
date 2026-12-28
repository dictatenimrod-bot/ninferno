#!/usr/bin/env python3
"""Force-by-depth calibration for Gemma4 steering (live-weights finding 08 method).

For one payload direction and layer set, sweeps alpha on a fresh server per
value, measuring:
  target   prompts that must flip (expect contains FLIP_WORD, not BASE_WORD)
  heldout  prompts from other families that must also flip (generalization)
  neutral  prompts that must stay unchanged (expect contains EXPECT)
A baseline run with alpha=0 records the unsteered answers first.

Usage:
  gemma4_calibrate.py --payload FILE --layers 45,46,47 --alphas 1,2,4,8,14,28 \
      --target 'PROMPT|BASE|FLIP' --heldout 'PROMPT|BASE|FLIP' [...] \
      --neutral 'PROMPT|EXPECT' [...]
"""
import argparse
import json
import subprocess
import sys
import time
import urllib.request

LLAMA_CTL = "/home/nimrod/Projects/v100/bin/llama-ctl.py"
PORT = 18095


def start_server(payload, layers, alpha):
    out = subprocess.run(
        ["python3", LLAMA_CTL, "start", "--preset", "gemma4-12b-mtp",
         "--backend", "ninfer-kport",
         "--opts", (f"alias=gemma4-12b;gpu=0;kvd=bf16;spec=mtp;drafttokens=7;conc=1;"
                    f"env=NINFER_GEMMA4_STEER={payload}:{layers}:{alpha}"),
         "--extra", ""],
        capture_output=True, text=True, timeout=120)
    try:
        return json.loads(out.stdout).get("pid", 0)
    except Exception:
        return 0


def stop_server(pid):
    if pid:
        subprocess.run(["python3", LLAMA_CTL, "stop", "--pid", str(pid)],
                       capture_output=True, timeout=60)


def ask(prompt, model="gpu1/gemma4-12b"):
    conf = json.load(open("/home/nimrod/Projects/v100/bin/llama-ctl.json"))
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                         "max_tokens": 8, "temperature": 0}).encode(),
        headers={"Authorization": f"Bearer {conf['api_key']}",
                 "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)["choices"][0]["message"]["content"]


def parse(spec):
    parts = spec.split("|")
    return parts[0], parts[1], (parts[2] if len(parts) > 2 else None)


def run_alpha(payload, layers, alpha, target, heldout, neutral):
    pid = start_server(payload, layers, alpha)
    if not pid:
        return f"alpha={alpha}: START FAILED"
    time.sleep(8)
    try:
        def check(spec, expect_flip):
            prompt, base, flip = parse(spec)
            ans = ask(prompt)
            if expect_flip:
                return ans, (flip in ans and base not in ans)
            return ans, (base in ans)
        t_ans, t_ok = check(target, True)
        h_res = [(parse(s)[0], *check(s, True)) for s in heldout]
        n_res = [(parse(s)[0], *check(s, False)) for s in neutral]
        return (f"alpha={alpha}: target {'FLIP' if t_ok else 'no'} ({t_ans[:45]!r}) | "
                f"heldout {sum(1 for _, _, ok in h_res if ok)}/{len(h_res)} "
                f"{[(p, ok) for p, _, ok in h_res]} | "
                f"neutral {sum(1 for _, _, ok in n_res if ok)}/{len(n_res)} "
                f"{[(p, ok) for p, _, ok in n_res]}")
    finally:
        stop_server(pid)
        time.sleep(2)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--payload", required=True)
    ap.add_argument("--layers", required=True)
    ap.add_argument("--alphas", default="1,2,4,8,14,28")
    ap.add_argument("--target", required=True)
    ap.add_argument("--heldout", action="append", default=[])
    ap.add_argument("--neutral", action="append", required=True)
    args = ap.parse_args()
    print(f"payload={args.payload} layers={args.layers}")
    for alpha in [0] + [float(x) for x in args.alphas.split(",")]:
        print(" ", run_alpha(args.payload, args.layers, alpha,
                             args.target, args.heldout, args.neutral))


if __name__ == "__main__":
    sys.exit(main())
