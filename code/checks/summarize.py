"""Compact table of the Gaussian check of Section III-B (gauss_pep.csv,
gauss_union.csv in the working folder). Output gauss_table.csv, released as
data/pm/pm_gauss_table.csv."""
import csv
f = float
P = list(csv.DictReader(open("gauss_pep.csv")))
Uu = list(csv.DictReader(open("gauss_union.csv")))
cases = []
for x in Uu:
    if x["case"] not in cases:
        cases.append(x["case"])
MINERR = 100
def rng(v):
    v = [x for x in v if x == x]
    return f"{min(v):.2f}-{max(v):.2f}" if v else "-"
print("case | rho | iota | nn (6)/MC fixed | nn Rayleigh | pw fixed | pw Rayleigh | TER ub/sim fixed | Rayleigh | SER ub/sim fixed | Rayleigh | kind TER fixed | kind TER Rayleigh | ind TER fixed | ind Rayleigh")
out = []
for c in cases:
    pp = [x for x in P if x["case"] == c]
    uu = [x for x in Uu if x["case"] == c and int(x["errors"]) >= MINERR]
    def pr(t, g): return [f(x["ratio"]) for x in pp if x["test"] == t and x["gain"] == g]
    def ur(k, g): return [f(x[k]) for x in uu if x["gain"] == g]
    row = [c, uu[0]["rho"], f"{f(uu[0]['iota']):.2f}", rng(pr("pep_nn", "fixed")), rng(pr("pep_nn", "rayleigh")),
           rng(pr("pep_pw", "fixed")), rng(pr("pep_pw", "rayleigh")),
           rng(ur("ratio_ter", "fixed")), rng(ur("ratio_ter", "rayleigh")),
           rng(ur("ratio_ser", "fixed")), rng(ur("ratio_ser", "rayleigh")),
           rng(ur("ratio_ter_kind", "fixed")), rng(ur("ratio_ter_kind", "rayleigh")),
           rng(ur("ratio_ter_ind", "fixed")), rng(ur("ratio_ter_ind", "rayleigh"))]
    out.append(row)
    print(" | ".join(row))
excl = [(x["case"], x["gain"], x["snr_db"], x["errors"]) for x in Uu if int(x["errors"]) < MINERR]
print("excluded (< %d errors):" % MINERR, excl)
# overall ranges
def allr(key, sel):
    v = [f(x[key]) for x in Uu if int(x["errors"]) >= MINERR and sel(x)]
    return f"{min(v):.3f}-{max(v):.3f}"
ov0 = lambda x: f(x["iota"]) > 0.1 and f(x["rho"]) == 0
r9 = lambda x: f(x["rho"]) > 0
no = lambda x: f(x["iota"]) < 0.1
for nm, s in (("no overlap", no), ("overlap rho0", ov0), ("rho0.9", r9)):
    print(nm, "TER", allr("ratio_ter", s), "SER", allr("ratio_ser", s), "TERkind", allr("ratio_ter_kind", s),
          "SERkind", allr("ratio_ser_kind", s), "TERind", allr("ratio_ter_ind", s), "SERind", allr("ratio_ser_ind", s))
for t in ("pep_nn", "pep_pw"):
    for g in ("fixed", "rayleigh"):
        v = [f(x["ratio"]) for x in P if x["test"] == t and x["gain"] == g and f(x["iota"]) > 0.1]
        print(t, g, "overlap", f"{min(v):.3f}-{max(v):.3f}")
with open("gauss_table.csv", "w") as fo:
    fo.write("case,rho,iota,nn_fixed,nn_rayleigh,pw_fixed,pw_rayleigh,ter_fixed,ter_rayleigh,ser_fixed,ser_rayleigh,ter_kind_fixed,ter_kind_rayleigh,ter_ind_fixed,ter_ind_rayleigh\n")
    for r in out:
        fo.write(",".join(r) + "\n")
