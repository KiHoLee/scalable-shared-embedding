"""Rate-matched (15-bit) OMA references (Section IV, statement on the
always-zero top bit of coded OMA). Outputs released as
data/pm/pm_oma15_uncoded.csv and data/pm/pm_oma15_coded.csv.

V = 30,522 < 2^15, so the top bit b15 of every 16-bit token index is zero.
The released OMA references of Fig. 2 send 16 bits per token. This script
compares them with rate-matched variants at the same frame energy (unit
average under p_v) and the same dimensions per user (8 subcarriers, 16 real
dimensions at U = 4), on the same tokens, gains and noise.

Part uncoded (adjacent subcarriers, as the uncoded OMA of Fig. 2):
  none16      released uncoded OMA (exp_pm.dec_oma: 16 BPSK bits, bit k on
              real dimension k, b15 = 0 sent as -1, sign decisions)
  none15_eq   15 BPSK bits b14..b0 on real dimensions 0..14, amplitude
              sqrt(16/15), dimension 15 empty: the energy of the always-zero
              bit goes to the other 15 equally (+0.28 dB per bit); sign
              decisions
  none15_rep  15 BPSK bits at unit amplitude, dimension 15 repeats b14, so
              the last subcarrier carries one BPSK bit at full subcarrier
              energy; maximum-ratio combining of dimensions 14 and 15
  spc         b14..b0 and their parity in place of b15, BPSK, Wagner
              decoding (ML over the 2^15 codewords)
  spc_ml      the same code, ML over the V valid ids
Seeds and blocks as exp_pm_semfig2.run_oma (block b: tokens after
torch.manual_seed(5000 + snr + 100 T + 1000 b), channel after
torch.manual_seed(777 + snr + 1000 b), 40,000 frames). Every variant reseeds
before rev_channel.channel, so all variants see the same gains and noise,
and none16 of blocks 0-4 reproduces the oma rows of pm_semfig2.csv.
25 blocks (1,000,000 frames) per point; flat, fs4, fs8; 0-20 dB.

Part coded (as exp_pm_semfig2.run_coded: interleaved RM(2,5), Gray 16-QAM,
table scaled to unit energy per real dimension under p_v, weights |g|^2,
seed 9500 + 100 T + snr, chunks of 2,000 frames):
  rm16_valid  released decoder: ML over the V valid ids (all have b15 = 0)
  rm15_sub    rate-matched decoder: b15 = 0 known, ML over all 2^15
              codewords of the subcode of RM(2,5) without the all-ones row
              (ids V..32767 decoded are out of range, [UNK] in the SER)
  rm16_full   decoder unaware of b15 = 0: ML over all 2^16 codewords
The transmitted frames are the same for the three (b15 = 0 multiplies the
all-ones row), so they differ only in the candidate set, and per frame
errors(valid) <= errors(sub) <= errors(full). The valid scores are computed
with the released matrix of V rows, so rm16_valid reproduces pm_semfig2.csv
(fs4, fs8) and pm_content_ov_codedref.csv (flat, 10 dB) exactly.
Placements: flat comb; fs4 and fs8 comb and adapted. Frames 200,000 below
12 dB, 2,000,000 from 12 dB on.
Part extra: fs8 adapted at 16, 18, 20 dB with 20e6, 100e6, 1e9 frames (the
released frame counts of pm_semfig2.csv). The released runs are
  --part extra --snr 16                              -> oma15_extra_16.csv
  --part extra --snr 18 --chunk 5000 --seed_base 9600
                                     -> oma15_extra_18_c5000_s9600.csv
(released as data/pm/pm_oma15_extra_16.csv and
pm_oma15_extra_18_c5000_s9600.csv). The 16 dB run reproduces the released
point of pm_semfig2.csv exactly (113 errors in 2e7 frames). The 18 dB run
uses other chunks and seeds, so it is an independent run of the same point
(29 errors in 1e8 frames against 36 released). The 20 dB point keeps the
2,000,000 frames of part coded.

Outputs (in --out): oma15_uncoded.csv, oma15_coded.csv, oma15_extra.csv,
columns channel, placement, scheme, snr_db, frames, tokens, errors, ter,
ser_sem, oor_errors (wrong ids outside [0, V)), and *_check.csv against the
released rows.

Run on a GPU from the code folder:
  python checks/exp_oma15.py --part uncoded
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

import exp_pm as pm  # noqa: E402
import exp_pm_ext as px  # noqa: E402
import exp_pm_oma as po  # noqa: E402
import exp_pm_semfig2 as sf  # noqa: E402
import rev_channel as rc  # noqa: E402
from sse_lib import DEVICE, D, write_csv  # noqa: E402

U = 4
SNRS = list(range(0, 21, 2))
CHANS = (("flat", 1), ("fs4", 4), ("fs8", 8))
HDR = ["channel", "placement", "scheme", "snr_db", "frames", "tokens", "errors", "ter",
       "ser_sem", "oor_errors"]
HDR_CHK = ["channel", "placement", "scheme", "snr_db", "ref_file", "ref_frames", "ref_errors",
           "here_frames", "here_errors", "exact"]


class Acc(sf.Acc):
    def __init__(self, ctx):
        super().__init__(ctx)
        self.oor = 0

    def add(self, idx, dec):
        super().add(idx, dec)
        self.oor += int(((dec < 0) | (dec >= self.V)).sum())

    def row(self, cn, place, scheme, snr):
        tok = U * self.frames
        return [cn, place, scheme, snr, self.frames, tok, self.errors, self.errors / tok,
                self.sem / tok, self.oor]


# ----------------------------------------------------------------------
# uncoded
# ----------------------------------------------------------------------
UNC = ("none16", "none15_eq", "none15_rep", "spc", "spc_ml")


def uncoded_frame(scheme, ids):
    """(N, d) frame and the per-user real symbols (N, U, 16) before 1/sqrt(d)."""
    N = ids.shape[0]
    if scheme == "none15_eq":
        b = po.bits_lsb(ids, 15)                                   # (N,U,15)
        s = (2.0 * b.float() - 1.0) * math.sqrt(16.0 / 15.0)
        s = torch.cat([s, torch.zeros(N, U, 1, device=ids.device)], -1)
    elif scheme == "none15_rep":
        b = po.bits_lsb(ids, 15)
        s = 2.0 * b.float() - 1.0
        s = torch.cat([s, s[..., 14:15]], -1)
    elif scheme in ("spc", "spc_ml"):
        c = po.code_bits("spc", ids.reshape(-1)).view(N, U, 16)
        s = 2.0 * c.float() - 1.0
    else:
        raise ValueError(scheme)
    return s.reshape(N, D) / math.sqrt(D)


def uncoded_detect(scheme, r, w, Mspc):
    """r, w (N,U,d) from rev_channel.channel; user u reads dims 16u..16u+15."""
    n = D // U
    blk = torch.stack([r[:, u, u * n:(u + 1) * n] for u in range(U)], 1)
    wb = torch.stack([w[:, u, u * n:(u + 1) * n] for u in range(U)], 1)
    if scheme == "none15_eq":
        return po.dec_sign(blk[..., :15])
    if scheme == "none15_rep":
        z = blk[..., :15].clone()
        z[..., 14] = wb[..., 14] * blk[..., 14] + wb[..., 15] * blk[..., 15]
        return po.dec_sign(z)
    if scheme == "spc":
        return po.dec_wagner(blk, wb)
    if scheme == "spc_ml":
        return po.dec_ml(blk, wb, Mspc)
    raise ValueError(scheme)


@torch.no_grad()
def run_uncoded_point(ctx, cn, taps, snr, blocks, Mspc):
    accs = {s: Acc(ctx) for s in UNC}
    chk = {}
    for b in range(blocks):
        torch.manual_seed(5000 + snr + 100 * taps + 1000 * b)
        ids = px.sample(ctx.pdc, 40_000, U, 0.0).cpu()
        dec = pm.dec_oma(ids, snr, pm.COND[cn], 777 + snr + 1000 * b)
        idd = ids.to(DEVICE)
        accs["none16"].add(idd, dec.to(DEVICE))
        for s in UNC[1:]:
            torch.manual_seed(777 + snr + 1000 * b)
            x = uncoded_frame(s, idd)
            r, w = rc.channel(x, snr, U, **pm.COND[cn])
            accs[s].add(idd, uncoded_detect(s, r, w, Mspc))
        if b == 0:
            chk[40_000] = accs["none16"].snap()
        if b == 4:
            chk[200_000] = accs["none16"].snap()
    return accs, chk


def part_uncoded(ctx, a, out, t0):
    A, _ = po.table("spc", "bpsk", ctx.pd, ctx.V)
    Mspc = po.ml_matrix(A)
    # energy check of the frames on 400,000 tokens drawn with p_v
    torch.manual_seed(1)
    ids = px.sample(ctx.pd, 100_000, U, 0.0)
    for s in UNC[1:]:
        e = float(uncoded_frame(s, ids).pow(2).sum(-1).mean())
        print(f"[energy] {s} mean frame energy {e:.5f}", flush=True)
    rows, chks = [], []
    snrs = [10] if a.smoke else SNRS
    for cn, taps in CHANS:
        for snr in snrs:
            accs, chk = run_uncoded_point(ctx, cn, taps, snr, 1 if a.smoke else a.blocks, Mspc)
            for s in UNC:
                rows.append(accs[s].row(cn, "adjacent", s, snr))
            print(f"[uncoded] {cn} {snr} dB " + " ".join(
                f"{s} ter {accs[s].errors / (U * accs[s].frames):.4e} ser {accs[s].sem / (U * accs[s].frames):.4e}"
                for s in UNC) + f" t={time.time() - t0:.0f}s", flush=True)
            # released references
            if cn in ("fs4", "fs8") and 200_000 in chk:
                r = sf.released("pm_semfig2.csv", channel=cn, scheme="oma", snr_db=snr)
                ref = ("pm_semfig2.csv", int(r["frames"]), int(r["errors"]))
                here = chk[200_000]
            else:
                r = sf.released("pm_figs.csv", graph="g1", channel=cn, scheme="oma", snr_db=snr)
                ref = ("pm_figs.csv", 40_000, int(round(float(r["ser"]) * U * 40_000)))
                here = chk[40_000]
            chks.append([cn, "adjacent", "none16", snr, ref[0], ref[1], ref[2], here[0], here[1],
                         int(ref[1] == here[0] and ref[2] == here[1])])
            print(f"[check] {cn} none16 {snr} dB released {ref[2]}/{ref[1]} here {here[1]}/{here[0]}",
                  flush=True)
            if not a.smoke:
                write_csv(out / "oma15_uncoded.csv", HDR, rows)
                write_csv(out / "oma15_uncoded_check.csv", HDR_CHK, chks)


# ----------------------------------------------------------------------
# coded
# ----------------------------------------------------------------------
CODED = ("rm16_valid", "rm15_sub", "rm16_full")


def coded_tables(ctx):
    """Released rm_il matrix over the V valid ids and the matrix of the ids
    V..65535 with the same scaling."""
    A, Mv, e = sf.coded_table(ctx)                      # (V,16), released
    perm = torch.tensor(json.load(open(pm.DATA / "pm_oma_coded_il.json"))["interleaver"])
    G = po.rm25_generator()
    c0 = (po.bits_msb(torch.arange(2 ** 16), 16) @ G) % 2
    # ids < 2^15 (b15 = 0) give the subcode spanned by the rows without the all-ones row
    assert torch.equal(c0[:2 ** 15], (po.bits_msb(torch.arange(2 ** 15), 15) @ G[1:]) % 2)
    c = c0[:, perm]
    Af = po.modulate(c, "gray4") / math.sqrt(e)
    assert torch.equal(Af[:ctx.V].to(DEVICE), A), "valid rows differ"
    Mx = po.ml_matrix(Af[ctx.V:].to(DEVICE))            # rows V..65535
    return A, Mv, Mx, e


@torch.no_grad()
def run_coded_point(ctx, A, Mv, Mx, place, taps, snr, frames, ckpts=(), chunk=po.CHUNK,
                    seed_base=9500):
    torch.manual_seed(seed_base + 100 * taps + snr)
    S = po.K // U
    sig2 = 1.0 / (D * 10 ** (snr / 10))
    sig = math.sqrt(sig2)
    a = 1.0 / math.sqrt(D)
    accs = {s: Acc(ctx) for s in CODED}
    snaps = {}
    n_sub = 2 ** 15 - ctx.V
    k = 0
    while k < frames:
        n = min(chunk, frames - k)
        idx = torch.multinomial(ctx.pd, n * U, replacement=True).view(n, U)
        g = po.gains(n, U, taps)
        sub = po.subcarriers(place, g, sig2)
        w = po.noise(n, U, S, sig)
        r, wt = po.observe(g, sub, a * A[idx], w)
        x = torch.cat([wt * r, wt], -1).reshape(n * U, -1)
        sv = x @ Mv.T                                   # as po.dec_ml
        iv = sv.argmax(1)
        bv = sv.gather(1, iv[:, None]).squeeze(1)
        sx = x @ Mx.T
        is_ = sx[:, :n_sub].argmax(1)
        bs = sx.gather(1, is_[:, None]).squeeze(1)
        if_ = sx.argmax(1)
        bf = sx.gather(1, if_[:, None]).squeeze(1)
        del sv, sx
        dv = iv
        ds = torch.where(bs > bv, is_ + ctx.V, iv)
        df = torch.where(bf > bv, if_ + ctx.V, iv)
        for s, d_ in (("rm16_valid", dv), ("rm15_sub", ds), ("rm16_full", df)):
            accs[s].add(idx, d_.view(n, U))
        k += n
        if k in ckpts:
            snaps[k] = {s: accs[s].snap() for s in CODED}
    return accs, snaps


def coded_settings():
    return [("flat", 1, "comb"), ("fs4", 4, "comb"), ("fs4", 4, "adapted"),
            ("fs8", 8, "comb"), ("fs8", 8, "adapted")]


def part_coded(ctx, a, out, t0):
    A, Mv, Mx, e = coded_tables(ctx)
    print(f"[coded] rm_il energy before scaling {e:.4f}; extra rows {Mx.shape[0]}", flush=True)
    rows, chks = [], []
    snrs = [10] if a.smoke else SNRS
    for cn, taps, place in coded_settings():
        for snr in snrs:
            fr = 20_000 if a.smoke else (sf.HI if snr >= 12 else sf.LO)
            accs, _ = run_coded_point(ctx, A, Mv, Mx, place, taps, snr, fr)
            for s in CODED:
                rows.append(accs[s].row(cn, place, s, snr))
            print(f"[coded] {cn} {place} {snr} dB " + " ".join(
                f"{s} {accs[s].errors}/{accs[s].frames} ser {accs[s].sem / (U * accs[s].frames):.4e} "
                f"oor {accs[s].oor}" for s in CODED) + f" t={time.time() - t0:.0f}s", flush=True)
            ref = None
            if cn in ("fs4", "fs8"):
                r = sf.released("pm_semfig2.csv", channel=cn, scheme=f"coded_il_{place}", snr_db=snr)
                if int(r["frames"]) == fr:
                    ref = ("pm_semfig2.csv", fr, int(r["errors"]))
                else:   # extended released point: compare with pm_oma_coded_il.csv at fr
                    r = sf.released("pm_oma_coded_il.csv", code="rm_il", placement=place,
                                    channel=cn, snr_db=snr)
                    if int(r["frames"]) == fr:
                        ref = ("pm_oma_coded_il.csv", fr, int(r["errors"]))
            elif snr == 10:
                with open(pm.DATA / "pm_content_ov_codedref.csv") as f:
                    r = next(csv.DictReader(f))
                ref = ("pm_content_ov_codedref.csv", int(r["frames"]), int(r["errors"]))
            if ref is not None:
                ac = accs["rm16_valid"]
                chks.append([cn, place, "rm16_valid", snr, ref[0], ref[1], ref[2], ac.frames,
                             ac.errors, int(ref[1] == ac.frames and ref[2] == ac.errors)])
                print(f"[check] {cn} {place} {snr} dB released {ref[2]}/{ref[1]} ({ref[0]}) "
                      f"here {ac.errors}/{ac.frames}", flush=True)
            if not a.smoke:
                write_csv(out / "oma15_coded.csv", HDR, rows)
                write_csv(out / "oma15_coded_check.csv", HDR_CHK, chks)


EXTRA = ((16, 20_000_000), (18, 100_000_000), (20, 1_000_000_000))


def part_extra(ctx, a, out, t0):
    A, Mv, Mx, _ = coded_tables(ctx)
    rows, chks = [], []
    todo = [(snr, a.frames or fr) for snr, fr in EXTRA if a.snr is None or snr == a.snr]
    for snr, fr in todo:
        accs, snaps = run_coded_point(ctx, A, Mv, Mx, "adapted", 8, snr, fr, ckpts=(sf.HI,),
                                      chunk=a.chunk, seed_base=a.seed_base)
        for s in CODED:
            rows.append(accs[s].row("fs8", "adapted", s, snr))
        print(f"[extra] fs8 adapted {snr} dB " + " ".join(
            f"{s} {accs[s].errors}/{accs[s].frames} oor {accs[s].oor}" for s in CODED)
            + f" t={time.time() - t0:.0f}s", flush=True)
        r = sf.released("pm_semfig2.csv", channel="fs8", scheme="coded_il_adapted", snr_db=snr)
        ac = accs["rm16_valid"]
        chks.append(["fs8", "adapted", "rm16_valid", snr, "pm_semfig2.csv", int(r["frames"]),
                     int(r["errors"]), ac.frames, ac.errors,
                     int(int(r["frames"]) == ac.frames and int(r["errors"]) == ac.errors)])
        if sf.HI in snaps:
            chks.append(["fs8", "adapted", "rm16_valid", snr, "first 2e6 frames", sf.HI, -1,
                         sf.HI, snaps[sf.HI]["rm16_valid"][1], -1])
        tag = ("" if a.snr is None else f"_{a.snr}") + \
            ("" if (a.chunk, a.seed_base) == (po.CHUNK, 9500) else f"_c{a.chunk}_s{a.seed_base}")
        write_csv(out / f"oma15_extra{tag}.csv", HDR, rows)
        write_csv(out / f"oma15_extra{tag}_check.csv", HDR_CHK, chks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["uncoded", "coded", "extra"])
    ap.add_argument("--blocks", type=int, default=25)
    ap.add_argument("--snr", type=int, default=None, help="part extra: one SNR only")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--chunk", type=int, default=po.CHUNK, help="part extra: frames per chunk")
    ap.add_argument("--seed_base", type=int, default=9500, help="part extra: seed base")
    ap.add_argument("--frames", type=int, default=0, help="part extra: frames (0: released)")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "out"))
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ctx = sf.Ctx()
    print(f"[setup] V {ctx.V} unk {ctx.unk} device {DEVICE}", flush=True)
    {"uncoded": part_uncoded, "coded": part_coded, "extra": part_extra}[a.part](ctx, a, out, t0)
    print("[done]", a.part, round((time.time() - t0) / 60, 1), "min", flush=True)


if __name__ == "__main__":
    main()
