"""Discrete atoms of the interference behind the deviations of (6) for near
neighbors. Same pairs (class nn: 128 v per user drawn with p_v, CPU seed 100 + u,
16 nearest w in ||xi||), interference frames (seed 200 + u, K = 65,536) and
closed-form noise integration as gauss_check.pep_test, fixed gain h = 1.
For each pair the Monte Carlo pairwise probability is split by the frames in
which some other user sends v (atom_v), sends w (atom_w), or neither (rest):
  mc_all, mc_no_v (frames without atom_v), mc_no_w, mc_rest, and (6).
Supports the accuracy statement on (6) in Section III-B. Output
out/gauss_atoms.csv next to gauss_check.py (released as
data/pm/pm_gauss_atoms.csv). Run on a GPU: python atom_diag.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import gauss_check as gc

torch.backends.cuda.matmul.allow_tf32 = False
torch.set_grad_enabled(False)
U, D, DEV = gc.U, gc.D, gc.DEVICE
NAMES = ("trained_r0.9", "mix_i1", "pair_opp", "pair_same", "full_alt", "full_equal", "adapt_t0.15")
SNRS = (10, 20)
ctx = gc.cf.Ctx()
E, pd = ctx.E, ctx.pd
pdc = pd.cpu()
mu, C = gc.bo.moments(E, pd)
rows = []
for case in gc.cases(ctx, False):
    if case["name"] not in NAMES:
        continue
    M, c = case["M"], case["c"]
    acc = {k: [0.0] * len(SNRS) for k in ("eq6", "all", "no_v", "no_w", "rest")}
    mass = {"v": 0.0, "w": 0.0}
    npair = 0
    for u in range(U):
        others = [k for k in range(U) if k != u]
        nu = sum(M[k] * mu for k in others) / c
        Sig = sum(M[k][:, None] * C * M[k][None, :] for k in others) / c ** 2
        g = torch.Generator().manual_seed(100 + u)
        vs = torch.multinomial(pdc, 128, replacement=True, generator=g).tolist()
        Em = E * M[u]
        a = (Em * Em).sum(1)
        vi, wi = [], []
        for v in vs:
            d2 = a[v] + a - 2 * Em @ Em[v]
            d2[v] = float("inf")
            d2[d2 <= 1e-9] = float("inf")
            nn = torch.topk(d2, 16, largest=False).indices.tolist()
            cand = torch.multinomial(pdc, 64, replacement=True, generator=g)   # keep the generator in step
            vi += [v] * 16
            wi += nn
        vi = torch.tensor(vi, device=DEV)
        wi = torch.tensor(wi, device=DEV)
        Dl = ((E[vi] - E[wi]) * M[u]).double()
        P = Dl.shape[0]
        npair += P
        n2 = (Dl * Dl).sum(1)
        thr = n2 / (2 * c)
        m_a = Dl @ nu.double()
        v_a = ((Dl @ Sig.double()) * Dl).sum(1).clamp_min(0)
        sd = [math.sqrt(gc.sigma2(s)) * n2.sqrt() for s in SNRS]
        sums = {k: torch.zeros(len(SNRS), P, dtype=torch.float64, device=DEV) for k in ("all", "no_v", "no_w", "rest")}
        cnt = {k: torch.zeros(P, dtype=torch.float64, device=DEV) for k in ("no_v", "no_w", "rest")}
        gk = torch.Generator(device=DEV).manual_seed(200 + u)
        K = 65536
        for k0 in range(0, K, 2048):
            s = torch.multinomial(pd, 2048 * (U - 1), replacement=True, generator=gk).view(2048, U - 1)
            z = sum(E[s[:, j]] * M[others[j]] for j in range(U - 1)) / c
            t = Dl @ z.double().T
            av = (s[None] == vi[:, None, None]).any(-1)
            aw = (s[None] == wi[:, None, None]).any(-1)
            sel = {"no_v": ~av, "no_w": ~aw, "rest": ~av & ~aw}
            for k in sel:
                cnt[k] += sel[k].sum(1)
            for j in range(len(SNRS)):
                q = gc.qfun((thr[:, None] + t) / sd[j][:, None])
                sums["all"][j] += q.sum(1)
                for k in sel:
                    sums[k][j] += (q * sel[k]).sum(1)
        mass["v"] += float((1 - cnt["no_v"] / K).sum())
        mass["w"] += float((1 - cnt["no_w"] / K).sum())
        for j, snr in enumerate(SNRS):
            acc["eq6"][j] += float(gc.qfun((thr + m_a) / torch.sqrt(gc.sigma2(snr) * n2 + v_a)).sum())
            acc["all"][j] += float((sums["all"][j] / K).sum())
            for k in ("no_v", "no_w", "rest"):
                acc[k][j] += float((sums[k][j] / cnt[k].clamp_min(1)).sum())
    for j, snr in enumerate(SNRS):
        r = dict(case=case["name"], snr_db=snr, pairs=npair, atom_v_mass=mass["v"] / npair, atom_w_mass=mass["w"] / npair,
                 **{f"pep_{k}": acc[k][j] / npair for k in acc})
        for k in ("all", "no_v", "no_w", "rest"):
            r[f"ratio_{k}"] = r["pep_eq6"] / r[f"pep_{k}"]
        rows.append(r)
        print(" ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()), flush=True)
with open(os.path.join(gc.OUT, "gauss_atoms.csv"), "w") as f:
    f.write(",".join(rows[0].keys()) + "\n")
    for r in rows:
        f.write(",".join(str(v) for v in r.values()) + "\n")
print("[done]")
