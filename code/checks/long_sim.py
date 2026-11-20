"""Long fixed-gain simulations at 20 dB for the masks whose 4,000,000-frame run in
gauss_check.py left too few token errors (comb: 1, trained_r0: 10).
Same codebook, masks, c and rule (4) as gauss_check.py; 40,000,000 frames per
mask, seed 7210 + k for chunk k = 0 to 9 of 4,000,000 frames (the main run
used seed 7200 at 20 dB). Output out/gauss_long20.json next to
gauss_check.py, released as data/pm/pm_gauss_long20.json (Section III-B).
Run on a GPU: python long_sim.py
"""
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import gauss_check as gc

torch.backends.cuda.matmul.allow_tf32 = False
torch.set_grad_enabled(False)
t0 = time.time()
ctx = gc.cf.Ctx()
cs = {c["name"]: c for c in gc.cases(ctx, False) if c["name"] in ("comb", "trained_r0")}
out = {}
for name, case in cs.items():
    tot = dict(frames=0, tokens=0, errors=0, sem=0.0)
    for k in range(10):
        s = gc.bo.retry(gc.simulate, ctx.E, ctx.pd, ctx.Wn, case["M"], case["c"], 0.0, 20, "fixed",
                        7210 + k, 4_000_000, min_frames=4_000_000, min_err=10 ** 12)
        tot["frames"] += s["frames"]; tot["tokens"] += s["tokens"]; tot["errors"] += s["errors"]
        tot["sem"] += s["ser"] * s["tokens"]
        print(f"{name} chunk {k} errors {s['errors']} total {tot['errors']} {(time.time() - t0) / 60:.1f} min", flush=True)
    tot["ter"] = tot["errors"] / tot["tokens"]
    tot["ser"] = tot["sem"] / tot["tokens"]
    tot["ter_ci95"] = [max(tot["errors"] - 1.96 * math.sqrt(tot["errors"]), 0) / tot["tokens"],
                       (tot["errors"] + 1.96 * math.sqrt(tot["errors"])) / tot["tokens"]]
    out[name] = tot
    json.dump(out, open(os.path.join(gc.OUT, "gauss_long20.json"), "w"), indent=1)
print("[done]", round((time.time() - t0) / 60, 1), "min", flush=True)
