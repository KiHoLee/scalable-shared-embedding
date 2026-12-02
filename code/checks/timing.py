"""Decoding time per token of rule (4) at V = 30,522, d = 64, U = 4, fp32 with
TF32 off (as in every evaluation), against coded OMA (maximum likelihood over
the V codewords of RM(2,5) in 16-QAM on d/U = 16 real dimensions, as
exp_pm_oma.dec_ml) and the output layer of BERT base (V x d0, d0 = 768).
The tables are random: time does not depend on their values.

Schemes (per user and token, multiply-accumulates):
  ours_flat   one matmul with E (x) m_u, norms precomputed       V d
  ours_fs     two matmuls (E and E*E) as exp_pm_semfig4a            2 V d
  coded_oma   [w r, w] (2m = 32) times the (32, V) table            2 V d / U
  lm_head     hidden (768) times the (768, V) output layer          V d0
Each includes the argmax over V (lm_head: logits only, then argmax).

Batches: 1 token (latency) and 1,536 tokens (384 frames x 4 users, the
chunk of the simulations). GPU: median of 200 (batch) or 2,000 (single)
timed calls after 50 warm-up calls, torch.cuda.synchronize around each.
CPU: one thread, median of 50 calls. Output out/timing.csv. Two runs are
released as data/pm/pm_decode_timing.csv (column run). The counts V d per
token support the complexity statement at the end of Section IV.
The GPU is shared with other jobs, so the times are upper bounds.
"""
from __future__ import annotations

import csv
import os
import time
from pathlib import Path

import torch

V, d, d0, U = 30522, 64, 768, 4
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = False


def med(x):
    x = sorted(x)
    return x[len(x) // 2]


def bench(fn, dev, reps, warm=50):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return med(ts)


def make(dev, ntok):
    g = torch.Generator(device="cpu").manual_seed(0)
    E = torch.randn(V, d, generator=g).to(dev)
    m = torch.randn(d, generator=g).to(dev)
    cand = E * m                                   # E (x) m_u, one user
    cand2 = cand * cand
    nrm = cand2.sum(1)                             # flat fading: norms precomputed
    A = torch.randn(V, 2 * (2 * d // (2 * U)), generator=g).to(dev)   # (V, 32): [2aA, -a^2 A^2]
    Wout = torch.randn(V, d0, generator=g).to(dev)
    r = torch.randn(ntok, d, generator=g).to(dev)
    w = torch.rand(ntok, d, generator=g).to(dev)
    z = torch.randn(ntok, A.shape[1], generator=g).to(dev)
    h = torch.randn(ntok, d0, generator=g).to(dev)
    wf = torch.rand(ntok, 1, generator=g).to(dev)
    fns = {
        "ours_flat": lambda: (2 * (wf * r) @ cand.T - wf * nrm[None]).argmax(1),
        "ours_fs": lambda: (2 * (w * r) @ cand.T - w @ cand2.T).argmax(1),
        "coded_oma": lambda: (z @ A.T).argmax(1),
        "lm_head": lambda: (h @ Wout.T).argmax(1),
    }
    return fns


def main():
    rows = []
    macs = {"ours_flat": V * d, "ours_fs": 2 * V * d, "coded_oma": 2 * V * d // U, "lm_head": V * d0}
    plan = [("cuda", 1536, 200), ("cuda", 1, 2000)]
    torch.set_num_threads(1)
    plan += [("cpu", 1, 50)]
    for devn, ntok, reps in plan:
        dev = torch.device(devn)
        with torch.no_grad():
            fns = make(dev, ntok)
            for k, fn in fns.items():
                t = bench(fn, dev, reps, warm=50 if devn == "cuda" else 5)
                rows.append([devn, k, ntok, macs[k], t, t / ntok * 1e6])
                print(rows[-1], flush=True)
    name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    with open(OUT / "timing.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["device", "scheme", "tokens_per_call", "macs_per_token", "s_per_call", "us_per_token"])
        wr.writerows(rows)
    with open(OUT / "timing_env.txt", "w") as f:
        f.write(f"gpu {name}\nCUDA_VISIBLE_DEVICES {os.environ.get('CUDA_VISIBLE_DEVICES')}\n"
                f"torch {torch.__version__}\nthreads_cpu 1\n")
    print("[done]", name, flush=True)


if __name__ == "__main__":
    main()
