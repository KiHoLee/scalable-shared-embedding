"""Isotropy of the BERT and GTR codebooks (1) and its effect on Proposition 2
(Section III-B, statement on the eigenvalues and rank correlations).
Outputs released as data/pm/pm_iso_stats.json, pm_iso_sim_bert.csv and
pm_iso_sim_gtr.csv.

Run on a GPU (reads code/ unchanged, writes only code/checks/out/):
  python iso_check.py --part stats
  python iso_check.py --part sim --sources bert
  python iso_check.py --part sim --sources gtr --tag _gtr
Codebook: exp_pm.codebook(W, 64, 'pwhite', seed=s, pd) with p_v from the first
40,000 AG News training articles; seed s = 0 is the codebook of the paper, the
seed only draws the rotation R (torch QR of a Gaussian matrix).

part stats -> iso_stats.json
  A  whitened vectors z_v before the rotation and the division (sum_v p_v z_v,
     sum_v p_v z_v z_v^T - I), the spread of q_v = ||z_v||^2/d under p_v, the
     norm of the mean ||sum_v p_v e_v||, the spectra of d sum_v p_v e_v e_v^T
     (second moment) and of d C (covariance), and the diagonal of the second
     moment under each R.
  B  c^2 against U + rho sum_u gamma_u for rho = 0, 0.7, 0.9: closed form of the
     earlier analysis c^2 = sum_i (C_ii[(1-rho) sum_u m_ui^2 + rho (sum_u m_ui)^2]
     + e_bar_i^2 (sum_u m_ui)^2) and a Monte Carlo check at rho = 0.
  C  near-neighbor pairs: 512 tokens v drawn with p_v (seed 11) and their 16
     nearest tokens w in ||e_v - e_w|| (the same pairs for every R, since the
     rotation keeps distances), and for every user the 16 nearest in the masked
     distance ||xi|| (fixed R). Per pair: r_xi = ||xi||^2/||e_v - e_w||^2
     (average over R equals one for every codebook), r_sig = xi^T Sigma_u xi /
     (||e_v - e_w||^2 iota_u/(c^2 d)) with the actual covariance, r_nu = xi^T nu_u
     / (||xi||^2/(2c)), and the ratio of the argument of Q in (6) to the
     isotropic argument (8) at 0, 10 and 20 dB (fixed gain, c^2 = U in (8)).
     The same quantities averaged over 256 Haar rotations isolate the
     anisotropy of the codebook from the spread caused by one fixed R.
part sim -> iso_sim.csv, iso_train.json
  TER and SER of rule (4) for the fixed mask sets of exp_pm_boundov.py and for
  entries trained as in the paper (U = 4, flat fading, L = 64, 16, 8, 4, 2, 1,
  seed 1, 3,000 steps) for each codebook and R, at a fixed unit gain and under
  Rayleigh fading with exact gains, 0 to 20 dB, 100,000 frames per point.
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
import exp_pm_boundov as bo
from sse_lib import DEVICE, D

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)
U = 4
RSEEDS = [0, 1, 2, 3, 4]
SOURCES = ["bert", "gtr"]
SNRS = [0, 5, 10, 15, 20]
FIXED = ["comb", "mix_i0.5", "mix_i1", "mix_i2", "pair_opp", "pair_same",
         "full_alt", "full_rand", "full_equal"]
TRAIN_L = [64, 16, 8, 4, 2, 1]


def wq(x: torch.Tensor, p: torch.Tensor, qs=(0.05, 0.5, 0.95)):
    """Weighted quantiles of x under weights p."""
    o = torch.argsort(x)
    cp = torch.cumsum(p[o], 0)
    cp = cp / cp[-1]
    return [float(x[o][int(torch.searchsorted(cp, torch.tensor(q, dtype=cp.dtype)).clamp(max=len(x) - 1))])
            for q in qs]


def whitened(W: torch.Tensor, pd: torch.Tensor, d: int = D):
    """z_v of exp_pm.codebook('pwhite') before rotation and division."""
    p = pd.double()
    W64 = W.double()
    mu = (p[:, None] * W64).sum(0)
    Wc = W64 - mu
    C = (Wc * p[:, None]).T @ Wc
    lam, Vec = torch.linalg.eigh(C)
    lam, Vec = lam.flip(0)[:d], Vec.flip(1)[:, :d]
    return (Wc @ Vec) / lam.sqrt()                                   # float64 (V,d)


def haar(d: int, g: torch.Generator) -> torch.Tensor:
    A = torch.randn(d, d, generator=g, dtype=torch.float64)
    Q, R = torch.linalg.qr(A)
    return Q * torch.sign(torch.diagonal(R))[None]


def fixed_masks():
    s2 = math.sqrt(2.0)
    comb = torch.zeros(U, U)
    comb.fill_diagonal_(2.0)
    g = torch.Generator().manual_seed(0)
    return {
        "comb": bo.periodic(comb),
        "mix_i0.5": bo.periodic(bo.mix_pattern(0.5)),
        "mix_i1": bo.periodic(bo.mix_pattern(1.0)),
        "mix_i2": bo.periodic(bo.mix_pattern(2.0)),
        "pair_opp": bo.periodic(torch.tensor([[s2, 0.], [-s2, 0.], [0., s2], [0., -s2]])),
        "pair_same": bo.periodic(torch.tensor([[s2, 0.], [s2, 0.], [0., s2], [0., s2]])),
        "full_alt": bo.periodic(torch.tensor([[1.], [1.], [-1.], [-1.]])),
        "full_rand": (torch.randint(0, 2, (U, D), generator=g) * 2 - 1).float(),
        "full_equal": torch.ones(U, D),
    }


def gammas(M: torch.Tensor):
    Mb = M.sum(0, keepdim=True) - M
    return [float(x) for x in (M * Mb).sum(1) / M.shape[1]]


def c2_closed(mu, C, M, rho):
    Md = M.double()
    s = Md.pow(2).sum(0)
    t = Md.sum(0).pow(2)
    return float((torch.diagonal(C) * ((1 - rho) * s + rho * t) + mu.pow(2) * t).sum())


def load_paper_trained(src: str):
    name = "white_U4_L16_flat_s1" if src == "bert" else "gtr_pwhite_U4_L16_flat_s1"
    sd = torch.load(pm.MODELS / f"{name}.pt", map_location="cpu")
    m = pm.Masks(sd["E"], 16, U)
    m.load_state_dict(sd)
    return name, m


# ----------------------------------------------------------------------
# part stats
# ----------------------------------------------------------------------
@torch.no_grad()
def pair_stats(E, mu, C, M, c, pairs_v, pairs_w, snrs, users=U):
    """Per-pair ratios for all users, concatenated. E float64 on DEVICE."""
    Dl = E[pairs_v] - E[pairs_w]                                     # (P,d)
    dn2 = (Dl * Dl).sum(1)
    iot = pm.cross_energy(M.float().cpu())
    out = {k: [] for k in ["r_xi", "r_sig", "r_nu", "share"] + [f"arg_{s}" for s in snrs]}
    for u in range(users):
        others = [k for k in range(users) if k != u]
        nu = sum(M[k] * mu for k in others) / c
        Sig = sum(M[k][:, None] * C * M[k][None, :] for k in others) / c ** 2
        xi = Dl * M[u]
        n2 = (xi * xi).sum(1)
        q = ((xi @ Sig) * xi).sum(1).clamp_min(0)
        m = xi @ nu
        out["r_xi"].append(n2 / dn2)
        iso_q = dn2 * iot[u] / (U * D)                               # c^2 = U in (8)
        out["r_sig"].append(q / iso_q if iot[u] > 1e-6 else torch.full_like(q, float("nan")))
        out["r_nu"].append(m / (n2 / (2 * c)))
        for s in snrs:
            s2 = bo.sigma2(s)
            a6 = (n2 / (2 * c) + m) / torch.sqrt(s2 * n2 + q)
            a8 = dn2.sqrt() / (2 * torch.sqrt(U * s2 + torch.tensor(iot[u] / D, dtype=dn2.dtype)))
            out[f"arg_{s}"].append(a6 / a8)
        out["share"].append(q / (bo.sigma2(10) * n2 + q))
    return {k: torch.cat(v) for k, v in out.items()}


def summ(x: torch.Tensor):
    x = x[torch.isfinite(x)].double()
    if x.numel() == 0:
        return None
    qs = torch.quantile(x.cpu(), torch.tensor([0.05, 0.5, 0.95], dtype=torch.float64)).tolist()
    return dict(mean=float(x.mean()), q05=qs[0], med=qs[1], q95=qs[2],
                min=float(x.min()), max=float(x.max()), n=int(x.numel()))


@torch.no_grad()
def part_stats(a):
    res = {}
    snrs = [0, 10, 20]
    for srcname in SOURCES:
        t0 = time.time()
        src = pm.Source(srcname)
        pdc = src.dist()
        p = pdc.double()
        Z = whitened(src.W, pdc)
        r = {}
        # A: before rotation and division
        zm = (p[:, None] * Z).sum(0)
        S = (Z * p[:, None]).T @ Z
        qv = (Z * Z).sum(1) / D
        sup = p > 0
        r["V"] = int(len(p))
        r["support"] = int(sup.sum())
        r["z_mean_norm"] = float(zm.norm())
        r["z_second_moment_dev_maxabs"] = float((S - torch.eye(D, dtype=S.dtype)).abs().max())
        r["q_mean_p"] = float((p * qv).sum())
        r["q_std_p"] = float(((p * (qv - (p * qv).sum()) ** 2).sum()).sqrt())
        r["q_quantiles_p_05_50_95"] = wq(qv[sup], p[sup])
        r["q_quantiles_p_01_99"] = wq(qv[sup], p[sup], (0.01, 0.99))
        r["q_min_max_support"] = [float(qv[sup].min()), float(qv[sup].max())]
        top = torch.argsort(p, descending=True)[:10]
        r["top10_tokens"] = [dict(tok=src.tok.convert_ids_to_tokens(int(i)), p=float(p[i]), q=float(qv[i]))
                             for i in top]
        e0 = (Z / Z.norm(dim=1, keepdim=True).clamp_min(1e-8))       # unrotated codebook
        mu0 = (p[:, None] * e0).sum(0)
        M20 = (e0 * p[:, None]).T @ e0
        C0 = M20 - torch.outer(mu0, mu0)
        ev2 = torch.linalg.eigvalsh(D * M20)
        evc = torch.linalg.eigvalsh(D * C0)
        r["mean_norm"] = float(mu0.norm())
        r["mean_norm_sq"] = float(mu0.norm() ** 2)
        r["eig_second_moment"] = dict(min=float(ev2.min()), max=float(ev2.max()),
                                      spread=float(ev2.max() / ev2.min()), mean=float(ev2.mean()),
                                      frac_in_08_125=float(((ev2 > 0.8) & (ev2 < 1.25)).double().mean()),
                                      all=[float(x) for x in ev2])
        r["eig_cov"] = dict(min=float(evc.min()), max=float(evc.max()), spread=float(evc.max() / evc.min()),
                            mean=float(evc.mean()), max_over_mean=float(evc.max() / evc.mean()))
        # the direction of the largest eigenvalue: mean q of the tokens along it
        top_vec = torch.linalg.eigh(D * M20)[1][:, -1]
        proj2 = (e0 @ top_vec) ** 2
        r["top_dir_q_weighted_by_proj"] = float((p * proj2 * qv).sum() / (p * proj2).sum())
        bot_vec = torch.linalg.eigh(D * M20)[1][:, 0]
        proj2b = (e0 @ bot_vec) ** 2
        r["bottom_dir_q_weighted_by_proj"] = float((p * proj2b * qv).sum() / (p * proj2b).sum())
        # pairs: v by p_v (seed 11), 16 nearest by ||e_v - e_w|| (R invariant)
        Ed = e0.to(DEVICE)
        g = torch.Generator().manual_seed(11)
        vs = torch.multinomial(pdc, 512, replacement=True, generator=g).to(DEVICE)
        n2all = (Ed * Ed).sum(1)
        d2 = n2all[vs][:, None] + n2all[None] - 2 * Ed[vs] @ Ed.T
        d2[torch.arange(len(vs)), vs] = float("inf")
        d2[d2 <= 1e-10] = float("inf")
        nn = torch.topk(d2, 16, largest=False).indices                  # (512,16)
        pv = vs[:, None].expand(-1, 16).reshape(-1)
        pw = nn.reshape(-1)
        r["pairs"] = dict(n=int(len(pv)), dist_q05_med_q95=[float(x) for x in torch.quantile(
            d2.gather(1, nn).sqrt().reshape(-1).cpu(), torch.tensor([0.05, 0.5, 0.95], dtype=torch.float64))])
        masks = {k: v.double().to(DEVICE) for k, v in fixed_masks().items()}
        tname, tm = load_paper_trained(srcname)
        Ecb0 = pm.codebook(src.W, D, "pwhite", seed=0, pd=pdc).double()
        r["paper_trained"] = dict(name=tname, max_diff_stored_E=float((tm.E.double() - Ecb0).abs().max()))
        masks["trained_L16_paper"] = tm.masks().detach().double().to(DEVICE)
        r["iota"] = {k: pm.cross_energy(M.float().cpu()) for k, M in masks.items()}
        r["gamma"] = {k: gammas(M.cpu()) for k, M in masks.items()}
        r["R"] = {}
        for s in RSEEDS:
            E = pm.codebook(src.W, D, "pwhite", seed=s, pd=pdc).double()
            gq = torch.Generator().manual_seed(s)
            Q, _ = torch.linalg.qr(torch.randn(D, D, generator=gq))
            chk = float((e0.float() @ Q - E.float()).abs().max())
            mu = (p[:, None] * E).sum(0)
            M2 = (E * p[:, None]).T @ E
            C = M2 - torch.outer(mu, mu)
            ev = torch.linalg.eigvalsh(D * M2)
            dg = torch.diagonal(D * M2)
            off = (D * M2 - torch.diag(dg)).abs().max()
            rr = dict(codebook_eq_e0_Q_maxdiff=chk, mean_norm=float(mu.norm()),
                      eig_min=float(ev.min()), eig_max=float(ev.max()),
                      diag_min=float(dg.min()), diag_max=float(dg.max()), offdiag_maxabs=float(off),
                      mean_maxabs_entry=float(mu.abs().max()))
            Ed = E.to(DEVICE)
            mud, Cd = mu.to(DEVICE), C.to(DEVICE)
            cc = {}
            for k, M in masks.items():
                if k == "trained_L16_paper" and s != 0:
                    continue
                gsum = sum(gammas(M.cpu()))
                ent = dict(sum_gamma=gsum)
                for rho in (0.0, 0.7, 0.9):
                    c2 = c2_closed(mud, Cd, M, rho)
                    ent[f"c2_rho{rho}"] = c2
                    ent[f"c2iso_rho{rho}"] = U + rho * gsum
                    ent[f"c2_rel_dev_rho{rho}"] = c2 / (U + rho * gsum) - 1
                ent["c2_formula_dev_rho0"] = ent["c2_rho0.0"] - U - (1 - 0.0) * float(mu.norm() ** 2) * gsum
                ent["c2_mc_rho0"] = bo.frame_c(Ed.float(), pdc.to(DEVICE), M.float()) ** 2
                cc[k] = ent
            rr["c2"] = cc
            # pair ratios at this R (unmasked nearest neighbors)
            ps = {}
            for k, M in masks.items():
                if k == "trained_L16_paper" and s != 0:
                    continue
                c = math.sqrt(cc[k]["c2_rho0.0"])
                st = pair_stats(Ed, mud, Cd, M, c, pv, pw, snrs)
                ps[k] = {kk: summ(vv) for kk, vv in st.items()}
            rr["pairs_unmasked_nn"] = ps
            # pairs nearest in the masked distance (16 per v and user), fixed R
            psm = {}
            for k, M in masks.items():
                if k == "trained_L16_paper" and s != 0:
                    continue
                c = math.sqrt(cc[k]["c2_rho0.0"])
                acc = {}
                for u in range(U):
                    Em = Ed * M[u]
                    a2 = (Em * Em).sum(1)
                    dd = a2[vs][:, None] + a2[None] - 2 * Em[vs] @ Em.T
                    dd[torch.arange(len(vs)), vs] = float("inf")
                    dd[dd <= 1e-10] = float("inf")
                    nnm = torch.topk(dd, 16, largest=False).indices.reshape(-1)
                    st = pair_stats(Ed, mud, Cd, M, c, pv, nnm, snrs)
                    # keep only user u's entries (pair_stats loops over users)
                    P = len(pv)
                    for kk, vv in st.items():
                        acc.setdefault(kk, []).append(vv[u * P:(u + 1) * P])
                psm[k] = {kk: summ(torch.cat(vv)) for kk, vv in acc.items()}
            rr["pairs_masked_nn"] = psm
            r["R"][str(s)] = rr
            print(f"[stats] {srcname} R{s} eig [{rr['eig_min']:.3f},{rr['eig_max']:.3f}] diag "
                  f"[{rr['diag_min']:.3f},{rr['diag_max']:.3f}] |mean| {rr['mean_norm']:.4f} "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
        # averages over 256 Haar rotations (anisotropy alone)
        gh = torch.Generator().manual_seed(12345)
        e0d = e0.to(DEVICE)
        Dl0 = e0d[pv] - e0d[pw]
        dn2 = (Dl0 * Dl0).sum(1)
        acc = {k: {} for k in masks if k != "trained_L16_paper"}
        nR = 256
        for j in range(nR):
            Qh = haar(D, gh).to(DEVICE)
            mu = mu0.to(DEVICE) @ Qh
            C = Qh.T @ C0.to(DEVICE) @ Qh
            Dl = Dl0 @ Qh
            for k, M in masks.items():
                if k == "trained_L16_paper":
                    continue
                c = math.sqrt(U)
                for u in range(U):
                    others = [kk for kk in range(U) if kk != u]
                    nu = sum(M[kk] * mu for kk in others) / c
                    Sig = sum(M[kk][:, None] * C * M[kk][None, :] for kk in others) / c ** 2
                    xi = Dl * M[u]
                    key = f"u{u}"
                    a_ = acc[k].setdefault(key, dict(n2=torch.zeros_like(dn2), q=torch.zeros_like(dn2),
                                                     m=torch.zeros_like(dn2)))
                    a_["n2"] += (xi * xi).sum(1) / nR
                    a_["q"] += ((xi @ Sig) * xi).sum(1) / nR
                    a_["m"] += (xi @ nu) / nR
        ravg = {}
        for k, M in masks.items():
            if k == "trained_L16_paper":
                continue
            iot = pm.cross_energy(M.float().cpu())
            rx, rs, rn, ar = [], [], [], {s: [] for s in snrs}
            for u in range(U):
                a_ = acc[k][f"u{u}"]
                rx.append(a_["n2"] / dn2)
                rs.append(a_["q"] / (dn2 * iot[u] / (U * D)) if iot[u] > 1e-6
                          else torch.full_like(dn2, float("nan")))
                rn.append(a_["m"] / (dn2 / (2 * math.sqrt(U))))
                for s in snrs:
                    s2 = bo.sigma2(s)
                    a6 = (a_["n2"] / (2 * math.sqrt(U)) + a_["m"]) / torch.sqrt(s2 * a_["n2"] + a_["q"])
                    a8 = dn2.sqrt() / (2 * math.sqrt(U * s2 + iot[u] / D))
                    ar[s].append(a6 / a8)
            ravg[k] = dict(r_xi=summ(torch.cat(rx)), r_sig=summ(torch.cat(rs)), r_nu=summ(torch.cat(rn)),
                           **{f"arg_{s}": summ(torch.cat(ar[s])) for s in snrs})
        r["haar_avg_256"] = ravg
        res[srcname] = r
        json.dump(res, open(os.path.join(OUT, "iso_stats.json"), "w"), indent=1)
        print(f"[stats] {srcname} done {(time.time() - t0) / 60:.1f} min", flush=True)


# ----------------------------------------------------------------------
# part sim
# ----------------------------------------------------------------------
@torch.no_grad()
def part_sim(a):
    rows = []
    tlog = {}
    frames = 100_000 if not a.smoke else 4096
    srcs = (a.sources.split(",") if a.sources else SOURCES) if not a.smoke else ["bert"]
    rseeds = RSEEDS if not a.smoke else [1]
    Ls = TRAIN_L if not a.smoke else [4]
    iters = 3000 if not a.smoke else 50
    hdr = ["source", "rseed", "mask", "kind", "L", "iota", "c", "gain", "snr_db", "frames", "ter", "errors", "ser"]
    t0 = time.time()
    for srcname in srcs:
        src = pm.Source(srcname)
        pdc = src.dist()
        pd = pdc.to(DEVICE)
        Wn = src.Wn.to(DEVICE)
        for s in rseeds:
            E = pm.codebook(src.W, D, "pwhite", seed=s, pd=pdc).to(DEVICE)
            sets = {}
            for k, M in fixed_masks().items():
                M = M.to(DEVICE)
                sets[k] = ("fixed", 0, M, bo.frame_c(E, pd, M))
            Lfix = {"comb": 4, "mix_i0.5": 4, "mix_i1": 4, "mix_i2": 4, "pair_opp": 2, "pair_same": 2,
                    "full_alt": 1, "full_rand": 64, "full_equal": 1}
            for L in Ls:
                with torch.enable_grad():
                    m, _, tt = bo.retry(pm.train_masks, E.cpu(), L, U, pdc, pm.COND["flat"], iters, seed=1)
                M = m.masks().detach()
                nm = f"trained_L{L}"
                sets[nm] = ("trained", L, M, float(m.c))
                tlog[f"{srcname}_R{s}_{nm}"] = dict(train_s=round(tt, 1), iota=pm.cross_energy(M.cpu()),
                                                    gamma=gammas(M.cpu()), c=float(m.c),
                                                    pattern=[[round(float(x), 4) for x in row] for row in M[:, :L]])
                print(f"[train] {srcname} R{s} L{L} {tt:.0f}s iota {[round(x, 4) for x in pm.cross_energy(M.cpu())]}",
                      flush=True)
            if srcname == "bert" and s == 0 and not a.smoke:
                tm = bo.load_trained()
                sets["trained_L16_paper"] = ("paper", 16, tm.masks().detach(), float(tm.c))
            for k, (kind, L, M, c) in sets.items():
                if kind == "fixed":
                    L = Lfix[k]
                iot = sum(pm.cross_energy(M.cpu())) / U
                for gain in ("fixed", "rayleigh"):
                    for snr in SNRS:
                        seed = (700 if gain == "fixed" else 900) + snr + 1000 * s
                        ter, nerr, ser = bo.retry(bo.simulate, E, pd, Wn, M, c, snr, gain, frames, seed)
                        rows.append([srcname, s, k, kind, L, iot, c, gain, snr, frames, ter, nerr, ser])
                print(f"[sim] {srcname} R{s} {k} iota {iot:.3f} done {(time.time() - t0) / 60:.1f} min", flush=True)
            bo.write_csv(os.path.join(OUT, f"iso_sim{a.tag}{'_smoke' if a.smoke else ''}.csv"), hdr, rows)
            json.dump(tlog, open(os.path.join(OUT, f"iso_train{a.tag}{'_smoke' if a.smoke else ''}.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["stats", "sim"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--sources", default="")          # sim: comma-separated subset of SOURCES
    ap.add_argument("--tag", default="")              # sim: suffix of the output files
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_grad_enabled(False)
    {"stats": part_stats, "sim": part_sim}[a.part](a)
    print("[done]", a.part, flush=True)


if __name__ == "__main__":
    main()
