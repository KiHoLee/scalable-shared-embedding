"""Crossing SNRs from which coded OMA leads the masks (pairs of Fig. 2,
Section IV). Input data/pm/pm_semfig2.csv (the 16-bit curves of Fig. 2);
it gives the column '16 bits, Fig. 2' of Table R2 of the response, the rows
coded_*_released of pm_oma15_crossings.csv.
Run: python3 crossings.py <path to data/pm/pm_semfig2.csv>

Interpolation: log10 of the error rate, linear in SNR between the two
neighbouring 2 dB points where (coded - masks) changes sign from + to -
(the first such change; coded leads from there on)."""
import csv, math, sys

def load(path):
    d = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            d[(r["channel"], r["scheme"], int(r["snr_db"]))] = r
    return d

def curve(d, cn, sch, m):
    return {s: float(d[(cn, sch, s)][m]) for s in range(0, 21, 2) if (cn, sch, s) in d}

def cross(a, b):
    """first SNR where b (coded) goes below a (masks), log-linear."""
    snrs = sorted(set(a) & set(b))
    for s0, s1 in zip(snrs, snrs[1:]):
        if a[s0] <= 0 or b[s0] <= 0 or a[s1] <= 0 or b[s1] <= 0:
            continue
        f0 = math.log10(b[s0]) - math.log10(a[s0])
        f1 = math.log10(b[s1]) - math.log10(a[s1])
        if f0 > 0 and f1 <= 0:
            return s0 + (s1 - s0) * f0 / (f0 - f1)
    return None

if __name__ == "__main__":
    d = load(sys.argv[1])
    for cn in ("fs8", "fs4"):
        for mask, coded in (("adapted_B2", "coded_il_adapted"), ("static_class_L16", "coded_il_comb")):
            for m in ("ser_sem", "ter"):
                c = cross(curve(d, cn, mask, m), curve(d, cn, coded, m))
                print(cn, mask, coded, m, None if c is None else round(c, 2))
