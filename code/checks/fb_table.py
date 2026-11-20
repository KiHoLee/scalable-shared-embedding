"""Loss 1 - eta of (9) with a feedback term b_fb per update, from the data of
Fig. 4 (code/replot_pm.py fig_tradeoff): adapted masks pm_semfig4_adapted.csv
(fs4, 10 dB, column ter), static entry pm_semfig2.csv (static_class_L16, fs4,
10 dB). U = 4, V = 30,522.
    1 - eta = TER + (b_J + b_fb) / (F U log2 V)
b_J = J log2 U (J >= U), U ceil(log2 J) (1 < J < U), 0 (J = 1).
Feedback models (per update):
  none      b_fb = 0 (TDD reciprocity, as Fig. 4)
  rank      every user reports its ranking of the J blocks:
            U ceil(log2 J!) (J >= U); U ceil(log2 J) (J < U, best block only)
  gain q    every user reports J block metrics with q bits: U J q
            (TER from quantized-feedback runs fbq.csv when given, else unchanged)
Break-even F*: smallest real F with min_J loss_J(F) < static loss.
Section IV, break-even F with feedback; the final table is csi_table.py.
Usage: python3 fb_table.py <data/pm dir> [pm_csi_fbq.csv]
"""
import csv
import math
import sys
from pathlib import Path

D = Path(sys.argv[1])
FBQ = Path(sys.argv[2]) if len(sys.argv) > 2 else None
U, V = 4, 30522
PAY = U * math.log2(V)
FS = (1, 3, 10, 30, 100)


def rows(p):
    with open(p) as f:
        return list(csv.DictReader(f))


ter = {int(r["values"]): float(r["ter"]) for r in rows(D / "pm_semfig4_adapted.csv")
       if r["channel"] == "fs4" and float(r["snr_db"]) == 10}
st = [float(r["ter"]) for r in rows(D / "pm_semfig2.csv")
      if r["scheme"] == "static_class_L16" and r["channel"] == "fs4" and float(r["snr_db"]) == 10][0]
terq = {}
if FBQ and FBQ.exists():
    for r in rows(FBQ):
        terq[(int(r["J"]), int(r["q_fb"]))] = float(r["ter"])


def bJ(J):
    return J * math.log2(U) if J >= U else (U * math.ceil(math.log2(J)) if J > 1 else 0.0)


def fb(model, J):
    if model == "none":
        return 0.0
    if model == "rank":
        return U * math.ceil(math.log2(math.factorial(J))) if J >= U else (U * math.ceil(math.log2(J)) if J > 1 else 0.0)
    q = int(model[1:])
    return U * J * q if J > 1 else 0.0


def ter_of(model, J, measured):
    if measured and model.startswith("q") and J >= U:
        return terq.get((J, int(model[1:])), float("nan"))
    return ter[J]


def table(models, measured):
    print(f"static loss (TER) {st:.4f}, payload {PAY:.3f} bits per frame")
    print("model | bits per update b_J+b_fb at J=4,8,16,32,64 | best J (loss) at F=1,3,10,30,100 | break-even F*")
    out = {}
    for mdl in models:
        Js = sorted(ter)
        if measured and mdl.startswith("q"):
            Js = [J for J in Js if J < U or (J, int(mdl[1:])) in terq]
        bits = {J: bJ(J) + fb(mdl, J) for J in Js}
        best = []
        for F in FS:
            L = {J: ter_of(mdl, J, measured) + bits[J] / (F * PAY) for J in Js}
            j = min(L, key=L.get)
            best.append((F, j, L[j]))
        # break-even: F > bits / (PAY (st - ter)) for some J with ter < st
        fstar = min((bits[J] / (PAY * (st - ter_of(mdl, J, measured)))
                     for J in Js if ter_of(mdl, J, measured) < st), default=float("inf"))
        jstar = min((J for J in Js if ter_of(mdl, J, measured) < st),
                    key=lambda J: bits[J] / (PAY * (st - ter_of(mdl, J, measured))))
        out[mdl] = (bits, best, fstar, jstar)
        bs = ", ".join(f"{int(bits[J]) if J in bits else '-'}" for J in (4, 8, 16, 32, 64))
        bb = "; ".join(f"F={F}: J={j} {l:.4f}" for F, j, l in best)
        print(f"{mdl:5s} | {bs} | {bb} | F*={fstar:.2f} (J={jstar})")
    return out


print("== TER unchanged by feedback quantization (exact for none and rank) ==")
table(["none", "rank", "q1", "q2", "q3", "q4"], measured=False)
if terq:
    print("== quantized-gain feedback with the measured TER of fbq.csv ==")
    for (J, q), v in sorted(terq.items()):
        print(f"  J={J} q={q}: TER {v:.5f} (exact metrics {ter[J]:.5f}, x{v / ter[J]:.3f})")
    table(["q1", "q2", "q3"], measured=True)
print("ranking bits per user ceil(log2 J!):", {J: math.ceil(math.log2(math.factorial(J))) for J in (4, 8, 16, 32, 64)})
print("adapted TER:", {J: round(t, 5) for J, t in sorted(ter.items())})
