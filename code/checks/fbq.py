"""Adapted masks formed from quantized feedback (Section IV, cost of the gains
at the transmitter in the loss (9)).

The two-level adapted masks of exp_pm_ext.unit_masks need, at the
transmitter, each user's metric per block
    util_{u,j} = sum_{i in block j} log(1 + |g_{u,k(i)}|^2 SNR),
or only each user's ranking of the blocks (the turn-taking rule uses the
metric only through comparisons, so a ranking gives the same masks).
Here every user reports util_{u,j} quantized to q bits with equiprobable
levels (thresholds = quantiles of util at this J, class fs4, 10 dB, from a
pilot draw of 20,000 frames), and the transmitter applies the same rule to
the reported levels, ties broken uniformly at random (separate generator,
so the frames, tokens and noise are those of exp_pm_semfig4a.py).
q = 0 means exact metrics (no quantization) and must reproduce the TER of
data/pm/pm_semfig4_adapted.csv bit for bit.

Output: out/fbq.csv with columns channel, snr_db, J, q_fb, frames, errors,
tokens, ter, ser_sem, released as data/pm/pm_csi_fbq.csv.
"""
from __future__ import annotations

import csv
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

import exp_pm as pm
import exp_pm_ext as px
import exp_pm_semfig4a as s4
from sse_lib import DEVICE, D

U = px.U
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)


def util_of(g, ud, sig2):
    gam = 1.0 / (D * sig2)
    n, Uu, K = g.shape
    return torch.log1p(gam * g.abs() ** 2).repeat_interleave(2, dim=-1).view(n, Uu, D // ud, ud).sum(-1)


def masks_from_util(util, ud):
    """exp_pm_ext.unit_masks with the metric given (identical rule)."""
    n, Uu, nu = util.shape
    ar = torch.arange(n, device=util.device)
    M = torch.zeros(n, Uu, nu, device=util.device)
    if nu >= Uu:
        per = nu // Uu
        taken = torch.zeros(n, nu, dtype=torch.bool, device=util.device)
        owner = torch.full((n, nu), -1, dtype=torch.long, device=util.device)
        for r in range(per):
            order = range(Uu) if r % 2 == 0 else range(Uu - 1, -1, -1)
            for u in order:
                k = util[:, u].masked_fill(taken, -1e9).argmax(1)
                taken[ar, k] = True
                owner[ar, k] = u
        M[ar[:, None], owner, torch.arange(nu, device=util.device)[None]] = D / (ud * per)
    else:
        k = util.argmax(-1)
        for u in range(Uu):
            M[ar, u, k[:, u]] = D / ud
    return M.repeat_interleave(ud, dim=-1).sqrt()


@torch.no_grad()
def thresholds(J, taps, sig2, q):
    torch.manual_seed(999)
    g = px.gains(20000, taps, DEVICE)
    u = util_of(g, D // J, sig2).flatten()
    L = 2 ** q
    p = torch.arange(1, L, device=DEVICE, dtype=torch.float32) / L
    return torch.quantile(u[:1_000_000].float(), p)


@torch.no_grad()
def run(E, pd, Wn, unk, c, snr, taps, J, q, frames):
    ud = D // J
    sig = math.sqrt(1.0 / (D * 10 ** (snr / 10)))
    thr = thresholds(J, taps, sig * sig, q) if q > 0 else None
    jit = torch.Generator(device=DEVICE).manual_seed(4321 + 10 * J + q)
    torch.manual_seed(s4.seed_of(snr, taps, ud))            # same frames as pm_semfig4_adapted.csv
    K = D // 2
    V = E.shape[0]
    err = 0
    sem = torch.zeros((), dtype=torch.float64, device=DEVICE)
    for k0 in range(0, frames, 384):
        n = min(384, frames - k0)
        idx = px.sample(pd, n, U, 0.0)
        g = px.gains(n, taps, DEVICE)
        util = util_of(g, ud, sig * sig)
        if q > 0:
            lev = torch.bucketize(util.contiguous(), thr).float()
            util = lev + 0.5 * torch.rand(util.shape, generator=jit, device=DEVICE)
        M = masks_from_util(util, ud)
        x = (E[idx] * M).sum(1) / c
        xc = torch.complex(x[:, 0::2], x[:, 1::2])
        w = torch.complex(torch.randn(n, U, K, device=DEVICE), torch.randn(n, U, K, device=DEVICE)) * sig
        qq = (g * xc[:, None, :] + w) / g
        r = torch.stack([qq.real, qq.imag], -1).reshape(n, U, D)
        wt = (g.abs() ** 2).repeat_interleave(2, dim=-1)
        a_ = 1.0 / c
        sc = 2 * a_ * torch.einsum("nud,vd->nuv", wt * r * M, E) \
            - a_ * a_ * torch.einsum("nud,vd->nuv", wt * M * M, E * E)
        dec = sc.argmax(-1)
        dec = torch.where((dec < 0) | (dec >= V), torch.full_like(dec, unk), dec)
        wrong = dec != idx
        err += int(wrong.sum())
        cos = (Wn[idx] * Wn[dec]).sum(-1)
        sem += torch.where(wrong, 1.0 - cos, torch.zeros_like(cos)).double().sum()
    tokens = frames * U
    return err, tokens, float(sem) / tokens


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    src, E, pd, Wn, c = s4.setup()
    print("[fbq] device", DEVICE, "c", c, flush=True)
    ref = {int(r["values"]): (int(r["errors"]), float(r["ter"]))
           for r in s4.read_rows("pm_semfig4_adapted.csv")
           if r["channel"] == "fs4" and float(r["snr_db"]) == 10}
    hdr = ["channel", "snr_db", "J", "q_fb", "frames", "errors", "tokens", "ter", "ser_sem"]
    rows = []
    plan = [(J, 0) for J in (16, 8)] + [(J, q) for J in (4, 8, 16, 32, 64) for q in (1, 2, 3)]
    for J, q in plan:
        t0 = time.time()
        e, t, s = run(E, pd, Wn, src.unk, c, 10, 4, J, q, 40_000)
        rows.append(["fs4", 10, J, q, 40_000, e, t, e / t, s])
        msg = f"[row] J={J} q={q} errors {e} ter {e / t:.5g} ser {s:.5g} ({time.time() - t0:.1f} s)"
        if q == 0:
            msg += f" ref errors {ref[J][0]} -> {'MATCH' if ref[J][0] == e else 'DIFF'}"
        print(msg, flush=True)
        with open(OUT / "fbq.csv", "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(hdr)
            wr.writerows(rows)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
