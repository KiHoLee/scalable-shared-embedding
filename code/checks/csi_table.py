"""Cost of the gains at the transmitter in the loss (9): feedback bits and
pilots per update (Section IV, break-even F with ranked feedback).
Output released as data/pm/pm_csi_table.csv.

Loss 1 - eta of (9), extended by the cost of the gains at the transmitter,
    1 - eta = TER + (b_J + b_fb) / (F U log2 V) + a_p / F,
U = 4, V = 30,522, 10 dB, T = 4 taps (class fs4), K = 32 subcarriers.
  none     b_fb = 0, a_p = 0 (Fig. 4 as printed)
  tdd      reciprocity: no feedback bits, uplink pilots of U T complex
           symbols per update, a_p = U T / K of one frame (lower bound:
           T taps need T pilot symbols per user)
  rank     FDD, every user feeds back its ranking of the J blocks,
           b_fb = U ceil(log2 J!) (J >= U), U ceil(log2 J) (J < U); the rule
           of Sec. III-A uses the metric only by comparison, so the masks
           and the TER are those without feedback
  q        FDD, every user feeds back J block metrics with q bits,
           b_fb = U J q, TER measured with quantized metrics (pm_csi_fbq.csv)
Adapted masks J in {2,...,64} (J = 1 is the fixed full overlap and needs
no update). Static entry: TER of the entry of Fig. 2 (rho = 0) or the
entry trained for rho = 0.9 at 10 dB (pm_content_fs.csv). rho = 0.9:
adapted masks with the overlap chosen for rho (pm_content_ov_j.csv, best,
test).
Usage: python3 csi_table.py <data/pm> <fbq.csv> <out.csv>
"""
import csv
import math
import sys
from pathlib import Path

D, FBQ, OUTP = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
U, V, T, K = 4, 30522, 4, 32
PAY = U * math.log2(V)
FS = (1, 3, 10, 30, 100)


def rows(p):
    with open(p) as f:
        return list(csv.DictReader(f))


ter0 = {int(r["values"]): float(r["ter"]) for r in rows(D / "pm_semfig4_adapted.csv")
        if r["channel"] == "fs4" and float(r["snr_db"]) == 10}
st0 = [float(r["ter"]) for r in rows(D / "pm_semfig2.csv") if r["scheme"] == "static_class_L16"
       and r["channel"] == "fs4" and float(r["snr_db"]) == 10][0]
ter9 = {int(r["J"]): float(r["ter"]) for r in rows(D / "pm_content_ov_j.csv")
        if r["channel"] == "fs4" and r["role"] == "best" and r["split"] == "test"}
st9 = [float(r["ter"]) for r in rows(D / "pm_content_fs.csv") if r["scheme"] == "static_trained"
       and r["channel"] == "fs4" and float(r["snr_db"]) == 10 and abs(float(r["rho"]) - 0.9) < 1e-9][0]
terq = {(int(r["J"]), int(r["q_fb"])): float(r["ter"]) for r in rows(FBQ) if int(r["q_fb"]) > 0}


def bJ(J):
    return J * math.log2(U) if J >= U else U * math.ceil(math.log2(J))


def model(name, ter):
    """Return {J: (ter, bits per update, pilot fraction)}."""
    out = {}
    for J, t in ter.items():
        if J < 2:
            continue
        if name == "none":
            out[J] = (t, bJ(J), 0.0)
        elif name == "tdd":
            out[J] = (t, bJ(J), U * T / K)
        elif name == "rank":
            fb = U * math.ceil(math.log2(math.factorial(J))) if J >= U else U * math.ceil(math.log2(J))
            out[J] = (t, bJ(J) + fb, 0.0)
        else:
            q = int(name[1:])
            if (J, q) in terq:
                out[J] = (terq[(J, q)], bJ(J) + U * J * q, 0.0)
    return out


def loss(e, F):
    t, b, a = e
    return t + b / (F * PAY) + a / F


def analyze(name, ter, st, label):
    m = model(name, ter)
    best = []
    for F in FS:
        j = min(m, key=lambda J: loss(m[J], F))
        best.append((F, j, loss(m[j], F)))
    # break-even F*: t + (b/PAY + a)/F < st  <=>  F > (b/PAY + a)/(st - t)
    cand = {J: (e[1] / PAY + e[2]) / (st - e[0]) for J, e in m.items() if e[0] < st}
    js = min(cand, key=cand.get)
    return dict(case=label, model=name, static_loss=st, best=best, fstar=cand[js], fstar_J=js,
                bits={J: m[J][1] for J in sorted(m)})


res = []
for name in ("none", "tdd", "rank", "q1", "q2", "q3"):
    res.append(analyze(name, ter0, st0, "rho0"))
for name in ("none", "tdd", "rank"):
    res.append(analyze(name, ter9, st9, "rho0.9"))
with open(OUTP, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["case", "model", "static_loss"] + [f"bestJ_F{F}" for F in FS] + [f"loss_F{F}" for F in FS]
               + ["fstar", "fstar_J", "bits_per_update_J4_8_16_32_64"])
    for r in res:
        w.writerow([r["case"], r["model"], f"{r['static_loss']:.5f}"] + [j for _, j, _ in r["best"]]
                   + [f"{l:.5f}" for _, _, l in r["best"]] + [f"{r['fstar']:.2f}", r["fstar_J"],
                   " ".join(str(int(r["bits"].get(J, -1))) for J in (4, 8, 16, 32, 64))])
for r in res:
    bb = "  ".join(f"F={F}:J={j},{l:.4f}" for F, j, l in r["best"])
    print(f"{r['case']:6s} {r['model']:4s} static {r['static_loss']:.4f} | {bb} | F*={r['fstar']:.1f} (J={r['fstar_J']})"
          f" | bits {[int(r['bits'].get(J, -1)) for J in (4, 8, 16, 32, 64)]}")
print("eta at F=100 (none, tdd, rank, q2):",
      [round(1 - r["best"][-1][2], 4) for r in res if r["case"] == "rho0" and r["model"] in ("none", "tdd", "rank", "q2")])
print("pilot fraction U T / K =", U * T / K, " payload bits per frame =", round(PAY, 3))
