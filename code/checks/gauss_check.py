"""Accuracy of the Gaussian pairwise term (6) and whether the union sums (5)
with (6) stay above the simulated TER and SER, with and without mask overlap
(Section III-B). Outputs released as data/pm/pm_gauss_pep.csv and
data/pm/pm_gauss_union.csv.

Run on a GPU, from any folder:
  python code/checks/gauss_check.py [--smoke]
Reads the project code in code/ and the stored masks in data/pm/pm_models;
writes code/checks/out/gauss_*.{csv,json}.

Setting: U = 4, d = 64, BERT codebook whitened under p_v (exp_pm.codebook
'pwhite', as exp_pm_content_fs.Ctx), tokens drawn with p_v, a frame shares one
token among all users with probability rho (exp_pm_content.draw_all), flat
gain with exact knowledge, rule (4) over all V = 30,522 tokens.

Mask cases (name, rho):
  comb            L = 4, weight 2 on every 4th dimension (no overlap), rho 0
  adapt_t0        two-level adapted masks J = 16, B = 2 (exp_pm_ext.adaptive_masks
                  with equal gains, the flat-fading case), no overlap, rho 0
  trained_r0      trained static entry L = 16 of the flat class (white_U4_L16_flat_s1,
                  the entry of the bound check in Section III-B), rho 0
  trained_r0.9    static entry L = 16 trained for rho = 0.9 at 10 dB, flat
                  (sem_fig4_rho0.9_L16_s1, selected on validation frames), rho 0.9
  mix_i0.5/1/2, pair_opp, pair_same, full_alt, full_rand
                  built partial and full overlap of exp_pm_boundov.py, rho 0
  full_equal      J = 1, full overlap, rho 0 and rho 0.9
  adapt_t<tau>    adapted masks J = 16 with overlap level tau
                  (exp_pm_content_ov.overlap_masks), tau in {0.075, 0.15, 0.3}, rho 0.9
c: stored c for the trained entries, otherwise the root mean frame energy of
65,536 frames of exp_pm_content.draw_all at rho (seed 0).

Part A (pairwise term, independent frames): for every user, 128 tokens v drawn
with p_v (CPU seed 100 + u), each with its 16 nearest tokens w in the masked
distance ||xi|| (class nn) and 4 tokens w drawn with p_w (class pw). The
interference z of the other users is sampled from K = 65,536 frames with
independent tokens (seed 200 + u). The noise is integrated in closed form:
fixed gain   MC = mean_z Q(a_z),  a_z = (||xi||^2/(2c) + xi^T z)/(sigma ||xi||)
Rayleigh     MC = mean_z E_h Q(h a_z) = mean_z (1 - a_z/sqrt(2 + a_z^2))/2
and (6) is evaluated with the analytic nu_u, Sigma_u (codebook moments), at the
fixed gain and averaged over h^2 ~ Exp(1) by quadrature (96 log-spaced nodes).
'emp' replaces the analytic moments by the sampled mean and variance of
xi^T z (tests the Gaussian shape alone). 'noatom' is MC over the frames in
which no other user sends w (the discrete atom of the interference at w).
In shared frames the interference is c^-1 e_v o mbar_u, deterministic, so (6)
is exact and needs no test.

Part B (union sums against simulation): the clipped sums (5) with (6) for
TER and SER, the sum over every w != v. At the fixed gain h = 1 the sum over v
is taken EXACTLY over every token with p_v > 0 (weights p_v); under Rayleigh
fading (h^2 averaged inside the clip) over 5,000 tokens drawn with p_v (CPU
seed 6, as exp_pm_boundov part exact), an unbiased estimate; column
ub_*_mix_sub gives the subset value at either gain. beta averages the two kinds of
frame, (1 - rho) beta_ind + rho beta_sh, with beta_sh exact; the sums per kind
(each clipped) are reported as well. Rayleigh: 64 log-spaced nodes. Simulation of rule (4): fixed gain and flat Rayleigh,
frames until 3,000 token errors (and 1,000 in independent frames when
rho > 0), at least 100,000 and at most 4,000,000 frames (fixed) or 1,000,000
(Rayleigh); counted per kind, with the share of errors that decide another
user's token in independent frames.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

import exp_pm as pm
import exp_pm_content as pc
import exp_pm_content_fs as cf
import exp_pm_content_ov as ov
import exp_pm_ext as px
import exp_pm_boundov as bo
from sse_lib import DEVICE, D

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)
U = 4
SQ2 = math.sqrt(2.0)
SNRS = (0, 5, 10, 15, 20)
NH_UNION = 64      # Rayleigh nodes of the union sums
NCH = 8            # nodes per GPU step


def qfun(x):
    return 0.5 * torch.erfc(x / SQ2)


def qray(a):
    """E_h Q(h a), h^2 ~ Exp(1)."""
    return 0.5 * (1.0 - a / torch.sqrt(2.0 + a * a))


def sigma2(snr):
    return 1.0 / (D * 10 ** (snr / 10))


def h_nodes(n=96, lo=1e-7, hi=60.0, dtype=torch.float64):
    """Nodes x = h^2 and weights of E_x[f(x)], x ~ Exp(1): trapezoid in log x
    on [lo, hi]; the mass below lo goes to the first node (f is bounded)."""
    y = torch.linspace(math.log(lo), math.log(hi), n, dtype=dtype, device=DEVICE)
    x = torch.exp(y)
    dy = (y[1] - y[0])
    w = torch.exp(-x) * x * dy
    w[0] *= 0.5
    w[-1] *= 0.5
    w[0] += 1 - math.exp(-lo)
    return x, w


# ----------------------------------------------------------------------
# masks
# ----------------------------------------------------------------------
def load_masks(fname, L):
    sd = torch.load(pm.MODELS / fname, map_location="cpu")
    m = pm.Masks(sd["E"], L, U)
    m.load_state_dict(sd)
    return m.to(DEVICE).eval()


@torch.no_grad()
def calib(E, pd, M, rho, n=65536):
    torch.manual_seed(0)
    idx, _ = pc.draw_all(pd, n, U, rho)
    return float(((E[idx] * M[None]).sum(1)).pow(2).sum(1).mean().sqrt())


def gam_iota(M):
    tot = M.sum(0)
    gam = [float((M[u] * (tot - M[u])).sum() / D) for u in range(U)]
    return gam, pm.cross_energy(M.cpu())


def cases(ctx, smoke):
    E, pd = ctx.E, ctx.pd
    out = []
    comb = torch.zeros(U, D, device=DEVICE)
    for u in range(U):
        comb[u, u::U] = 2.0
    g = torch.ones(1, U, D // 2, dtype=torch.complex64, device=DEVICE)
    M2 = px.adaptive_masks(g, cf.B, 1.0 / (D * 10.0), cf.adapt_c(ctx), False)[0]
    bsets = bo.mask_sets(E, pd, names=["mix_i0.5", "mix_i1", "mix_i2", "pair_opp", "pair_same",
                                       "full_alt", "full_rand"])
    spec = [("comb", comb, 0.0, None), ("adapt_t0", M2, 0.0, None)]
    m0 = load_masks("white_U4_L16_flat_s1.pt", 16)
    print(f"[masks] trained_r0 stored E vs pwhite {float((m0.E - E).abs().max()):.2e}", flush=True)
    spec.append(("trained_r0", m0.masks().detach(), 0.0, float(m0.c)))
    m9 = load_masks("sem_fig4_rho0.9_L16_s1.pt", 16)
    print(f"[masks] trained_r0.9 stored E vs pwhite {float((m9.E - E).abs().max()):.2e}", flush=True)
    spec.append(("trained_r0.9", m9.masks().detach(), 0.9, float(m9.c)))
    for nm in ("mix_i0.5", "mix_i1", "mix_i2", "pair_opp", "pair_same", "full_alt", "full_rand"):
        spec.append((nm, bsets[nm]["M"].to(DEVICE), 0.0, None))
    ones = torch.ones(U, D, device=DEVICE)
    spec.append(("full_equal", ones, 0.0, None))
    spec.append(("full_equal_r0.9", ones, 0.9, None))
    for t in (0.075, 0.15, 0.3):
        spec.append((f"adapt_t{t:g}", ov.overlap_masks(M2[None], t)[0], 0.9, None))
    if smoke:
        spec = [s for s in spec if s[0] in ("comb", "trained_r0.9", "mix_i1", "adapt_t0.15")]
    for name, M, rho, cst in spec:
        assert torch.allclose(M.pow(2).sum(1), torch.full((U,), float(D), device=M.device), rtol=1e-3), name
        ccal = calib(E, pd, M, rho)
        c = cst if cst is not None else ccal
        gam, io = gam_iota(M)
        out.append(dict(name=name, M=M, rho=rho, c=c, c_cal=ccal, c_formula=math.sqrt(U + rho * sum(gam)),
                        gamma=gam, iota=io))
        print(f"[masks] {name} rho {rho} c {c:.4f} (cal {ccal:.4f}, formula {math.sqrt(U + rho * sum(gam)):.4f}) "
              f"iota {[round(x, 3) for x in io]} gamma {[round(x, 3) for x in gam]}", flush=True)
    return out


# ----------------------------------------------------------------------
# part A
# ----------------------------------------------------------------------
@torch.no_grad()
def pep_test(E, pd, M, c, n_v, n_nb, n_pw, K, kchunk=2048):
    mu, C = bo.moments(E, pd)
    S = len(SNRS)
    xs, ws = h_nodes()
    pdc = pd.cpu()
    res = {k: [] for k in ("eq6_f", "emp_f", "mc_f", "se_f", "noat_f", "eq6_r", "emp_r", "mc_r", "se_r",
                           "noat_r", "share", "skew", "exkurt", "var_ratio", "atom", "label", "gauss0_r",
                           "pw_p")}
    for u in range(U):
        others = [k for k in range(U) if k != u]
        nu = sum(M[k] * mu for k in others) / c
        Sig = sum(M[k][:, None] * C * M[k][None, :] for k in others) / c ** 2
        g = torch.Generator().manual_seed(100 + u)
        vs = torch.multinomial(pdc, n_v, replacement=True, generator=g).tolist()
        Em = E * M[u]
        a = (Em * Em).sum(1)
        vi, wi, lab = [], [], []
        for v in vs:
            d2 = a[v] + a - 2 * Em @ Em[v]
            d2[v] = float("inf")
            d2[d2 <= 1e-9] = float("inf")
            nn = torch.topk(d2, n_nb, largest=False).indices.tolist()
            fin = torch.isfinite(d2).cpu()
            cand = torch.multinomial(pdc, 16 * n_pw, replacement=True, generator=g).tolist()
            pw = [w for w in cand if bool(fin[w])][:n_pw]
            vi += [v] * (len(nn) + len(pw))
            wi += nn + pw
            lab += ["nn"] * len(nn) + ["pw"] * len(pw)
        vi = torch.tensor(vi, device=DEVICE)
        wi = torch.tensor(wi, device=DEVICE)
        Dl = ((E[vi] - E[wi]) * M[u]).double()
        P = Dl.shape[0]
        n2 = (Dl * Dl).sum(1)
        thr = n2 / (2 * c)
        m_a = Dl @ nu.double()
        v_a = ((Dl @ Sig.double()) * Dl).sum(1).clamp_min(0)
        sd = [math.sqrt(sigma2(s)) * n2.sqrt() for s in SNRS]
        z0 = torch.zeros(P, dtype=torch.float64, device=DEVICE)
        s1, s2_, s3, s4 = z0.clone(), z0.clone(), z0.clone(), z0.clone()
        acc = {k: torch.zeros(S, P, dtype=torch.float64, device=DEVICE)
               for k in ("qf", "qf2", "qr", "qr2", "nf", "nr")}
        n_noat = z0.clone()
        gk = torch.Generator(device=DEVICE).manual_seed(200 + u)
        for k0 in range(0, K, kchunk):
            kk = min(kchunk, K - k0)
            s = torch.multinomial(pd, kk * (U - 1), replacement=True, generator=gk).view(kk, U - 1)
            z = sum(E[s[:, j]] * M[others[j]] for j in range(U - 1)) / c
            t = Dl @ z.double().T                                            # (P,kk)
            noat = ~(s[None, :, :] == wi[:, None, None]).any(-1)              # (P,kk)
            n_noat += noat.sum(1)
            t2 = t * t
            s1 += t.sum(1); s2_ += t2.sum(1); s3 += (t2 * t).sum(1); s4 += (t2 * t2).sum(1)
            for j in range(S):
                aa = (thr[:, None] + t) / sd[j][:, None]
                qf = qfun(aa)
                qr = qray(aa)
                acc["qf"][j] += qf.sum(1); acc["qf2"][j] += (qf * qf).sum(1)
                acc["qr"][j] += qr.sum(1); acc["qr2"][j] += (qr * qr).sum(1)
                acc["nf"][j] += (qf * noat).sum(1); acc["nr"][j] += (qr * noat).sum(1)
        mt = s1 / K
        vt = (s2_ / K - mt * mt).clamp_min(0)
        m3 = s3 / K - 3 * mt * s2_ / K + 2 * mt ** 3
        m4 = s4 / K - 4 * mt * s3 / K + 6 * mt * mt * s2_ / K - 3 * mt ** 4
        okv = vt > 1e-14
        nanv = torch.full_like(vt, float("nan"))
        res["skew"].append(torch.where(okv, m3 / vt.clamp_min(1e-300) ** 1.5, nanv))
        res["exkurt"].append(torch.where(okv, m4 / vt.clamp_min(1e-300) ** 2 - 3, nanv))
        res["var_ratio"].append(torch.where(v_a > 1e-14, vt / v_a.clamp_min(1e-300), nanv))
        res["atom"].append(1 - n_noat / K)
        res["pw_p"].append(pd[wi].double())
        out = {k: [] for k in ("eq6_f", "emp_f", "mc_f", "se_f", "noat_f", "eq6_r", "emp_r", "mc_r", "se_r",
                               "noat_r", "share", "gauss0_r")}
        for j, snr in enumerate(SNRS):
            s2v = sigma2(snr)
            out["eq6_f"].append(qfun((thr + m_a) / torch.sqrt(s2v * n2 + v_a)))
            out["emp_f"].append(qfun((thr + mt) / torch.sqrt(s2v * n2 + vt)))
            den6 = torch.sqrt(s2v * n2[:, None] / xs[None] + v_a[:, None])
            out["eq6_r"].append((qfun((thr + m_a)[:, None] / den6) * ws[None]).sum(1))
            dene = torch.sqrt(s2v * n2[:, None] / xs[None] + vt[:, None])
            out["emp_r"].append((qfun((thr + mt)[:, None] / dene) * ws[None]).sum(1))
            # quadrature check: no interference, closed form qray
            den0 = torch.sqrt(s2v * n2[:, None] / xs[None])
            out["gauss0_r"].append((qfun(thr[:, None] / den0) * ws[None]).sum(1) / qray(thr / sd[j]))
            for key, a1, a2 in (("f", "qf", "qf2"), ("r", "qr", "qr2")):
                p = acc[a1][j] / K
                out[f"mc_{key}"].append(p)
                out[f"se_{key}"].append(((acc[a2][j] / K - p * p).clamp_min(0) / K).sqrt())
                out[f"noat_{key}"].append(acc["n" + key][j] / n_noat.clamp_min(1))
            out["share"].append(v_a / (s2v * n2 + v_a))
        for k, arr in out.items():
            res[k].append(torch.stack(arr))
        res["label"] += lab
    for k in list(res):
        if k == "label":
            continue
        dim = 1 if res[k][0].dim() == 2 else 0
        res[k] = torch.cat(res[k], dim).cpu()
    return res


def pep_rows(case, res):
    rows = []
    lab = res["label"]
    for st in ("nn", "pw"):
        sel = torch.tensor([x == st for x in lab])
        for j, snr in enumerate(SNRS):
            for g in ("f", "r"):
                eq6, emp, mc, se, na = (res[f"{k}_{g}"][j, sel] for k in ("eq6", "emp", "mc", "se", "noat"))
                m_mc = float(mc.mean())
                rsv = (mc > 0) & (se < 0.1 * mc)
                r = (eq6[rsv] / mc[rsv]).double() if bool(rsv.any()) else torch.tensor([float("nan")], dtype=torch.float64)
                qs = torch.quantile(r, torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64)).tolist() \
                    if r.numel() > 1 else [float(r[0])] * 3
                row = dict(test=f"pep_{st}", case=case["name"], rho=case["rho"], iota=sum(case["iota"]) / U,
                           gamma=sum(case["gamma"]) / U, c=case["c"], gain="fixed" if g == "f" else "rayleigh",
                           snr_db=snr, pairs=int(sel.sum()), eq6=float(eq6.mean()), emp=float(emp.mean()),
                           mc=m_mc, mc_se=float(se.pow(2).sum().sqrt() / sel.sum()),
                           mc_noatom=float(na.mean()),
                           ratio=float(eq6.mean()) / m_mc if m_mc > 0 else float("nan"),
                           ratio_tail=float(emp.mean()) / m_mc if m_mc > 0 else float("nan"),
                           ratio_noatom=float(eq6.mean()) / float(na.mean()) if float(na.mean()) > 0 else float("nan"),
                           ratio_q10=qs[0], ratio_med=qs[1], ratio_q90=qs[2], n_resolved=int(rsv.sum()),
                           var_ratio=float(torch.nanmedian(res["var_ratio"][sel])),
                           intf_share=float(res["share"][j, sel].mean()),
                           skew=float(torch.nanmedian(res["skew"][sel])),
                           exkurt=float(torch.nanmedian(res["exkurt"][sel])),
                           atom_mass=float(res["atom"][sel].mean()),
                           pw_mean=float(res["pw_p"][sel].mean()),
                           quad_check=float(res["gauss0_r"][j, sel].max()) if g == "r" else float("nan"))
                rows.append(row)
                print(f"[pep] {case['name']} {st} {row['gain'][:3]} {snr:>2} dB eq6 {row['eq6']:.3e} mc {m_mc:.3e} "
                      f"ratio {row['ratio']:.3f} tail {row['ratio_tail']:.3f} noatom {row['ratio_noatom']:.3f} "
                      f"q [{qs[0]:.3f},{qs[1]:.3f},{qs[2]:.3f}] n {int(rsv.sum())}/{int(sel.sum())} "
                      f"share {row['intf_share']:.3f} exk {row['exkurt']:.3f} atom {row['atom_mass']:.2e}", flush=True)
    return rows


# ----------------------------------------------------------------------
# part B: union sums over all support tokens
# ----------------------------------------------------------------------
@torch.no_grad()
def union_sums(E, pd, Wn, M, c, rho, toks, wts, batch=128, rayleigh=True):
    """Clipped sums of (5) with (6) per frame kind and for the mixture,
    fixed gain and Rayleigh: dict key -> tensor (S,), weighted by wts."""
    Ed, Md = E.double(), M.double()
    mu, C = bo.moments(Ed, pd.double())
    xs, ws = h_nodes(n=NH_UNION, dtype=torch.float32)
    S = len(SNRS)
    keys = [f"{q}_{k}_{g}" for q in ("ter", "ser") for k in ("ind", "sh", "mix") for g in ("f", "r")]
    acc = {k: torch.zeros(S, dtype=torch.float64, device=DEVICE) for k in keys}
    toks = torch.as_tensor(toks, device=DEVICE)
    wts = torch.as_tensor(wts, device=DEVICE, dtype=torch.float64)
    ac = 1.0 / c
    pre = []
    for u in range(U):
        others = [k for k in range(U) if k != u]
        Em = Ed * Md[u]
        nu = ac * sum(Md[k] * mu for k in others)
        A = ac * ac * sum((Md[u] * Md[k])[:, None] * C * (Md[u] * Md[k])[None, :] for k in others)
        EA = Ed @ A
        gsh = Md[u] * (Md.sum(0) - Md[u])                                    # m_u o mbar_u
        pre.append((Em, (Em * Em).sum(1), Ed @ (Md[u] * nu), EA, (EA * Ed).sum(1), gsh, (Ed * Ed) @ gsh))
    for i0 in range(0, len(toks), batch):
        vb = toks[i0:i0 + batch]
        wb = wts[i0:i0 + batch]
        B = len(vb)
        ar = torch.arange(B, device=DEVICE)
        semw = (1 - Wn[vb] @ Wn.T).clamp_min(0).double()
        for u in range(U):
            Em, a, b, EA, q, gsh, bsh = pre[u]
            n2 = a[vb][:, None] + a[None] - 2 * Em[vb] @ Em.T
            ok = n2 > 1e-10
            ok[ar, vb] = False
            n2 = n2.clamp_min(1e-10)
            var = (q[vb][:, None] + q[None] - 2 * EA[vb] @ Ed.T).clamp_min(0)
            num_i = ac * n2 / 2 + (b[vb][:, None] - b[None])
            num_s = ac * n2 / 2 + ac * (bsh[vb][:, None] - (Ed[vb] * gsh) @ Ed.T)
            sw = torch.where(ok, semw, torch.zeros_like(semw))
            cap = sw.max(1).values
            okf = ok.float()
            n2f, varf, nif, nsf, swf = n2.float(), var.float(), num_i.float(), num_s.float(), sw.float()
            for j, snr in enumerate(SNRS):
                s2 = sigma2(snr)
                # fixed gain (float64)
                qi = torch.where(ok, qfun(num_i / torch.sqrt(n2 * s2 + var)), torch.zeros_like(n2))
                qs = torch.where(ok, qfun(num_s / torch.sqrt(n2 * s2)), torch.zeros_like(n2))
                for k, qq in (("ind", qi), ("sh", qs), ("mix", (1 - rho) * qi + rho * qs)):
                    acc[f"ter_{k}_f"][j] += (wb * qq.sum(1).clamp(max=1.0)).sum() / U
                    acc[f"ser_{k}_f"][j] += (wb * torch.minimum((qq * sw).sum(1), cap)).sum() / U
                if not rayleigh:
                    continue
                # Rayleigh (float32 inside the quadrature)
                tr = {k: torch.zeros(B, dtype=torch.float64, device=DEVICE) for k in ("ind", "sh", "mix")}
                sr = {k: torch.zeros(B, dtype=torch.float64, device=DEVICE) for k in ("ind", "sh", "mix")}
                capf = cap.float()
                for x0 in range(0, len(xs), NCH):
                    x = xs[x0:x0 + NCH][:, None, None]
                    w = ws[x0:x0 + NCH][:, None].double()
                    qi = qfun(nif[None] / torch.sqrt(n2f[None] * (s2 / x) + varf[None])) * okf[None]
                    qs = qfun(nsf[None] / torch.sqrt(n2f[None] * (s2 / x))) * okf[None] if rho > 0 else qi
                    for k, qq in (("ind", qi), ("sh", qs), ("mix", (1 - rho) * qi + rho * qs)):
                        tr[k] += (w * qq.sum(2).clamp(max=1.0).double()).sum(0)
                        sr[k] += (w * torch.minimum((qq * swf[None]).sum(2), capf[None]).double()).sum(0)
                    del qi, qs
                for k in ("ind", "sh", "mix"):
                    acc[f"ter_{k}_r"][j] += (wb * tr[k]).sum() / U
                    acc[f"ser_{k}_r"][j] += (wb * sr[k]).sum() / U
    return {k: v.cpu() for k, v in acc.items()}


# ----------------------------------------------------------------------
# simulation
# ----------------------------------------------------------------------
@torch.no_grad()
def simulate(E, pd, Wn, M, c, rho, snr, gain, seed, max_frames, min_frames=100_000, chunk=1024,
             min_err=3000, min_err_ind=1000):
    torch.manual_seed(seed)
    a = 1.0 / c
    cand = E[None] * M[:, None, :] * a
    cn2 = cand.pow(2).sum(-1)
    sig = math.sqrt(sigma2(snr))
    tok, err, sem = [0, 0], [0, 0], [0.0, 0.0]
    other = 0
    frames = 0
    while frames < max_frames:
        n = chunk
        idx, flags = pc.draw_all(pd, n, U, rho)
        x = (E[idx] * M[None]).sum(1) * a
        if gain == "fixed":
            r = x[:, None, :] + sig * torch.randn(n, U, D, device=DEVICE)
        else:
            h = torch.sqrt(torch.empty(n, U, 1, device=DEVICE).exponential_())
            r = x[:, None, :] + sig * torch.randn(n, U, D, device=DEVICE) / h
        dec = torch.stack([(2 * r[:, u] @ cand[u].T - cn2[u][None]).argmax(1) for u in range(U)], 1)
        wrong = dec != idx
        cost = (1 - (Wn[idx] * Wn[dec]).sum(-1)).double() * wrong
        sh = flags.expand(n, U)
        for k, sel in enumerate((sh, ~sh)):
            tok[k] += int(sel.sum())
            err[k] += int((wrong & sel).sum())
            sem[k] += float(cost[sel].sum())
        # independent frames: wrong decisions equal to another user's token
        eq = (dec[:, :, None] == idx[:, None, :])                                   # (n,U,U)
        eq = eq & ~torch.eye(U, dtype=torch.bool, device=DEVICE)[None]
        other += int((eq.any(-1) & wrong & ~sh).sum())
        frames += n
        if frames >= min_frames and sum(err) >= min_err and (rho == 0 or err[1] >= min_err_ind):
            break
    nan = float("nan")
    return dict(frames=frames, tokens=sum(tok), errors=sum(err), err_sh=err[0], err_ind=err[1],
                ter=sum(err) / sum(tok), ser=sum(sem) / sum(tok),
                ter_sh=err[0] / tok[0] if tok[0] else nan, ter_ind=err[1] / tok[1] if tok[1] else nan,
                ser_sh=sem[0] / tok[0] if tok[0] else nan, ser_ind=sem[1] / tok[1] if tok[1] else nan,
                other_share=other / err[1] if err[1] else nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_grad_enabled(False)
    t0 = time.time()
    ctx = cf.Ctx()
    E, pd, Wn = ctx.E, ctx.pd, ctx.Wn
    pdc = ctx.pdc
    support = torch.nonzero(pdc > 0).flatten()
    wsup = pdc[support].double()
    wsup = wsup / wsup.sum()
    top = torch.topk(pdc, 5)
    info = dict(n_support=len(support), top_tokens=[(int(i), float(p)) for p, i in zip(top.values, top.indices)],
                snrs=list(SNRS))
    sfx = "_smoke" if a.smoke else ""
    g6 = torch.Generator().manual_seed(6)
    vsub = torch.multinomial(pdc, 300 if a.smoke else 5000, replacement=True, generator=g6)
    wsub = torch.full((len(vsub),), 1.0 / len(vsub), dtype=torch.float64)
    if a.smoke:
        n_v, n_nb, n_pw, K = 8, 8, 2, 4096
        g = torch.Generator().manual_seed(5)
        support = torch.multinomial(pdc, 600, replacement=True, generator=g)
        wsup = torch.full((600,), 1 / 600, dtype=torch.float64)
        maxf = (20_000, 20_000)
    else:
        n_v, n_nb, n_pw, K = 128, 16, 4, 65536
        maxf = (4_000_000, 1_000_000)
    cs = cases(ctx, a.smoke)
    if a.only:
        keep = a.only.split(",")
        cs = [x for x in cs if x["name"] in keep]
        sfx += "_" + a.only.replace(",", "+")
    pep_all, ub_all = [], []
    js = dict(info=info, cases={})
    for case in cs:
        M, c, rho = case["M"], case["c"], case["rho"]
        js["cases"][case["name"]] = {k: case[k] for k in ("rho", "c", "c_cal", "c_formula", "gamma", "iota")}
        res = bo.retry(pep_test, E, pd, M, c, n_v, n_nb, n_pw, K)
        pep_all += pep_rows(case, res)
        print(f"[time] {case['name']} pep {(time.time() - t0) / 60:.1f} min", flush=True)
        ub = bo.retry(union_sums, E, pd, Wn, M, c, rho, support.tolist(), wsup.tolist(), rayleigh=False)
        ubs = bo.retry(union_sums, E, pd, Wn, M, c, rho, vsub.tolist(), wsub.tolist())
        for k in ub:
            if k.endswith("_r"):
                ub[k] = ubs[k]
        print(f"[time] {case['name']} union {(time.time() - t0) / 60:.1f} min", flush=True)
        for j, snr in enumerate(SNRS):
            for gi, gain in enumerate(("fixed", "rayleigh")):
                g = "f" if gain == "fixed" else "r"
                seed = (7000 if g == "f" else 9000) + 10 * snr + int(100 * rho)
                sim = bo.retry(simulate, E, pd, Wn, M, c, rho, snr, gain, seed, maxf[gi])
                row = dict(case=case["name"], rho=rho, iota=sum(case["iota"]) / U, gamma=sum(case["gamma"]) / U,
                           c=c, gain=gain, snr_db=snr, **sim)
                for q in ("ter", "ser"):
                    for k in ("ind", "sh", "mix"):
                        row[f"ub_{q}_{k}"] = float(ub[f"{q}_{k}_{g}"][j])
                    row[f"ub_{q}_mix_sub"] = float(ubs[f"{q}_mix_{g}"][j])
                    row[f"ub_{q}_kind"] = (1 - rho) * row[f"ub_{q}_ind"] + rho * row[f"ub_{q}_sh"]
                    row[f"ratio_{q}_kind"] = row[f"ub_{q}_kind"] / row[q] if row[q] > 0 else float("nan")
                    row[f"ratio_{q}"] = row[f"ub_{q}_mix"] / row[q] if row[q] > 0 else float("nan")
                    row[f"ratio_{q}_ind"] = row[f"ub_{q}_ind"] / row[f"{q}_ind"] if row[f"{q}_ind"] > 0 else float("nan")
                    row[f"ratio_{q}_sh"] = (row[f"ub_{q}_sh"] / row[f"{q}_sh"]
                                           if rho > 0 and row[f"{q}_sh"] > 0 else float("nan"))
                ub_all.append(row)
                print(f"[ub] {case['name']} {gain[:3]} {snr:>2} dB TER ub {row['ub_ter_mix']:.4g} sim {row['ter']:.4g} "
                      f"({row['errors']} err, {row['frames']} fr) x{row['ratio_ter']:.3f} | SER ub {row['ub_ser_mix']:.4g} "
                      f"sim {row['ser']:.4g} x{row['ratio_ser']:.3f} | ind x{row['ratio_ter_ind']:.3f} "
                      f"sh x{row['ratio_ter_sh']:.3f} | other {row['other_share']:.3f}", flush=True)
        print(f"[time] {case['name']} done {(time.time() - t0) / 60:.1f} min", flush=True)
        for nm, rows in ((f"gauss_pep{sfx}.csv", pep_all), (f"gauss_union{sfx}.csv", ub_all)):
            with open(os.path.join(OUT, nm), "w") as f:
                f.write(",".join(rows[0].keys()) + "\n")
                for r_ in rows:
                    f.write(",".join(str(v) for v in r_.values()) + "\n")
        js["minutes"] = round((time.time() - t0) / 60, 1)
        json.dump(js, open(os.path.join(OUT, f"gauss_info{sfx}.json"), "w"), indent=1)
    print("[done]", round((time.time() - t0) / 60, 1), "min", flush=True)


if __name__ == "__main__":
    main()
