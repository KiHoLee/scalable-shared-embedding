"""Tables and crossing SNRs of the rate-matched (15-bit) OMA references against
the masks (Section IV, statement on the always-zero top bit of coded OMA).
Released as data/pm/pm_oma15_compare.csv and data/pm/pm_oma15_crossings.csv
(the out/ files below, renamed with the prefix pm_).

Inputs: out/oma15_uncoded.csv, out/oma15_coded.csv, out/oma15_extra_*.csv
(fs8 adapted long runs of exp_oma15.py --part extra --snr ...; replace the
2,000,000-frame rows of the same point when present; released as
data/pm/pm_oma15_extra_16.csv and pm_oma15_extra_18_c5000_s9600.csv), data/pm/pm_semfig2.csv (masks of Fig. 2), and
data/pm/pm_content_ov_snr.csv (adapted masks with the overlap chosen for
rho = 0.9, role best).

Outputs (out/):
  oma15_compare.csv   channel, placement, scheme, ref_scheme, snr_db, frames,
                      errors, ter, ser_sem, ter_ref, ser_sem_ref,
                      ter_ratio (scheme / ref), ser_ratio, snr_gain_ser_db and
                      snr_gain_ter_db (SNR saved at the error rate of the
                      reference at this SNR, log-linear interpolation; empty
                      where the curve does not reach that value in 0-20 dB)
  oma15_crossings.csv mask_scheme, oma_scheme, channel, metric,
                      crossing_snr_db (first SNR from which the OMA curve lies
                      below the mask curve, log10 linear in SNR between the 2
                      dB points; empty when it never does in 0-20 dB)

Run: python3 analyze_oma15.py <path to data/pm>
"""
import csv
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
PM = Path(sys.argv[1])
X = list(range(0, 21, 2))


def read(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def write(p, hdr, rows):
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(rows)
    print("[csv]", p)


def snr_at(c, y):
    for a, b in zip(X, X[1:]):
        if a in c and b in c and c[a] > 0 and c[b] > 0 and c[a] >= y >= c[b]:
            la, lb = math.log10(c[a]), math.log10(c[b])
            return a if la == lb else a + (b - a) * (la - math.log10(y)) / (la - lb)
    return None


def cross(mask, oma):
    xs = [x for x in X if x in mask and x in oma]
    for s0, s1 in zip(xs, xs[1:]):
        if min(mask[s0], oma[s0], mask[s1], oma[s1]) <= 0:
            continue
        f0 = math.log10(oma[s0]) - math.log10(mask[s0])
        f1 = math.log10(oma[s1]) - math.log10(mask[s1])
        if f0 > 0 and f1 <= 0:
            return s0 + (s1 - s0) * f0 / (f0 - f1)
        if s0 == xs[0] and f0 <= 0:
            return float(s0)
    return None


# ---- results of this check
unc = read(OUT / "oma15_uncoded.csv")
cod = read(OUT / "oma15_coded.csv")
for p in sorted(OUT.glob("oma15_extra_*.csv")):
    if p.name.endswith("_check.csv"):
        continue
    ext = {(r["channel"], r["placement"], r["scheme"], r["snr_db"]): r for r in read(p)}
    cod = [ext.get((r["channel"], r["placement"], r["scheme"], r["snr_db"]), r) for r in cod]
res = {}
for r in unc + cod:
    res[(r["channel"], r["placement"], r["scheme"], int(r["snr_db"]))] = r

# ---- compare table
rows = []
pairs = [("adjacent", s, "none16") for s in ("none15_eq", "none15_rep", "spc", "spc_ml")] + \
        [(pl, s, "rm16_valid") for pl in ("comb", "adapted") for s in ("rm15_sub", "rm16_full")]
for cn in ("flat", "fs4", "fs8"):
    for pl, s, ref in pairs:
        if (cn, pl, s, 0) not in res:
            continue
        curves = {}
        for sch in (s, ref):
            for m in ("ter", "ser_sem"):
                curves[(sch, m)] = {x: float(res[(cn, pl, sch, x)][m]) for x in X}
        for x in X:
            r, q = res[(cn, pl, s, x)], res[(cn, pl, ref, x)]
            ter, ser, ter0, ser0 = float(r["ter"]), float(r["ser_sem"]), float(q["ter"]), float(q["ser_sem"])
            gs = snr_at(curves[(s, "ser_sem")], ser0)
            gt = snr_at(curves[(s, "ter")], ter0)
            rows.append([cn, pl, s, ref, x, r["frames"], r["errors"], f"{ter:.6g}", f"{ser:.6g}",
                         f"{ter0:.6g}", f"{ser0:.6g}",
                         f"{ter / ter0:.4f}" if ter0 > 0 else "", f"{ser / ser0:.4f}" if ser0 > 0 else "",
                         "" if gs is None else f"{x - gs:.2f}", "" if gt is None else f"{x - gt:.2f}"])
write(OUT / "oma15_compare.csv",
      ["channel", "placement", "scheme", "ref_scheme", "snr_db", "frames", "errors", "ter", "ser_sem",
       "ter_ref", "ser_sem_ref", "ter_ratio", "ser_ratio", "snr_gain_ser_db", "snr_gain_ter_db"], rows)

# ---- crossings with the masks of Fig. 2
fig2 = {}
for r in read(PM / "pm_semfig2.csv"):
    fig2[(r["channel"], r["scheme"], int(r["snr_db"]))] = r
rho = {}
for r in read(PM / "pm_content_ov_snr.csv"):
    if r["role"] == "best" and r["rho"] == "0.9":
        rho[(r["channel"], int(r["snr_db"]))] = r


def mask_curve(cn, sch, m):
    if sch == "adapted_rho0.9":
        return {x: float(rho[(cn, x)][m]) for x in X}
    return {x: float(fig2[(cn, sch, x)][m]) for x in X}


def oma_curve(cn, sch, pl, m):
    if sch == "released":
        return {x: float(fig2[(cn, f"coded_il_{pl}", x)][m]) for x in X}
    return {x: float(res[(cn, pl, sch, x)][m]) for x in X}


cr = []
for cn in ("fs8", "fs4"):
    for mask, pl in (("adapted_B2", "adapted"), ("static_class_L16", "comb"), ("adapted_rho0.9", "adapted")):
        for m in ("ser_sem", "ter"):
            mc = mask_curve(cn, mask, m)
            for sch in ("released", "rm16_valid", "rm15_sub", "rm16_full"):
                c = cross(mc, oma_curve(cn, sch, pl, m))
                cr.append([mask, f"coded_{pl}_{sch}", cn, m, "" if c is None else f"{c:.2f}"])
            # uncoded variants on adjacent subcarriers
            for sch in ("none16", "none15_eq", "none15_rep", "spc", "spc_ml"):
                c = cross(mc, {x: float(res[(cn, "adjacent", sch, x)][m]) for x in X})
                cr.append([mask, f"uncoded_adjacent_{sch}", cn, m, "" if c is None else f"{c:.2f}"])
write(OUT / "oma15_crossings.csv", ["mask_scheme", "oma_scheme", "channel", "metric", "crossing_snr_db"], cr)
for r in cr:
    if r[1].startswith("coded"):
        print(*r)
