"""Crossing SNRs from which the rate-matched uncoded OMA variants lead the
trained entry (white, L=16, trained and evaluated on the NMSE class), U=4,
flat fading with imperfect gains. Log-linear interpolation of the error
rate in SNR between neighbouring points (5 dB apart), first change of sign
of log(oma)-log(ours) from + to -. Inputs pm_oma15_classes.csv and
pm_channel_eval.csv. Prints rows in the format of pm_oma15_crossings.csv (its rows for the
channel classes with imperfect gains, Section IV)."""
import csv, math, sys
cls, ch = sys.argv[1], sys.argv[2]
oma = {}
for r in csv.DictReader(open(cls)):
    oma[(r["cond"], r["scheme"], int(r["snr_db"]))] = (float(r["ter"]), float(r["ser_sem"]))
ours = {}
for r in csv.DictReader(open(ch)):
    if r["codebook"] == "white" and r["L"] == "16" and r["train_cond"] == r["eval_cond"] and r["eval_cond"].startswith("nmse"):
        ours[(r["eval_cond"], int(r["snr_db"]))] = (float(r["ter"]), float(r["sem_dist"]))
def cross(a, b):
    s = sorted(set(a) & set(b))
    for s0, s1 in zip(s, s[1:]):
        f0 = math.log10(b[s0]) - math.log10(a[s0]); f1 = math.log10(b[s1]) - math.log10(a[s1])
        if f0 > 0 and f1 <= 0:
            return s0 + (s1 - s0) * f0 / (f0 - f1)
    return None
w = csv.writer(sys.stdout)
for c in ("nmse01", "nmse05", "nmse10"):
    for sch in ("none16", "none15_eq", "none15_rep", "spc", "spc_ml"):
        for k, m in ((1, "ser_sem"), (0, "ter")):
            a = {s: ours[(c, s)][k] for s in (0, 5, 10, 15, 20)}
            b = {s: oma[(c, sch, s)][k] for s in (0, 5, 10, 15, 20)}
            x = cross(a, b)
            w.writerow(["trained_L16_" + c, "uncoded_adjacent_" + sch, "flat_" + c, m, "" if x is None else f"{x:.2f}"])
