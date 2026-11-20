"""Grouped ranges of the Gaussian check of Section III-B (gauss_pep.csv,
gauss_union.csv in the working folder, released as data/pm/pm_gauss_pep.csv
and pm_gauss_union.csv; union points with >= 100 errors)."""
import csv
f = float
P = list(csv.DictReader(open("gauss_pep.csv")))
Uu = list(csv.DictReader(open("gauss_union.csv")))
G = {"no overlap (comb, adapt_t0)": ["comb", "adapt_t0"], "trained_r0": ["trained_r0"],
     "trained_r0.9": ["trained_r0.9"], "built same sign": ["mix_i0.5", "mix_i1", "mix_i2", "pair_same", "full_rand"],
     "built opposite sign": ["pair_opp", "full_alt"], "full_equal r0": ["full_equal"], "full_equal r0.9": ["full_equal_r0.9"],
     "adapt tau": ["adapt_t0.075", "adapt_t0.15", "adapt_t0.3"]}
def r(v): return f"{min(v):.2f}-{max(v):.2f}"
for g, cs in G.items():
    pp = [x for x in P if x["case"] in cs]
    uu = [x for x in Uu if x["case"] in cs and int(x["errors"]) >= 100]
    s = [g, "iota " + r([f(x["iota"]) for x in uu])]
    for t in ("pep_nn", "pep_pw"):
        for gn in ("fixed", "rayleigh"):
            s.append(f"{t[4:]}_{gn[:3]} " + r([f(x["ratio"]) for x in pp if x["test"] == t and x["gain"] == gn]))
    for k in ("ratio_ter", "ratio_ter_kind", "ratio_ter_ind", "ratio_ser", "ratio_ser_kind"):
        for gn in ("fixed", "rayleigh"):
            s.append(f"{k[6:]}_{gn[:3]} " + r([f(x[k]) for x in uu if x["gain"] == gn]))
    s.append("other " + r([f(x["other_share"]) for x in uu if x["other_share"] != "nan"]))
    s.append("exk_nn " + r([f(x["exkurt"]) for x in pp if x["test"] == "pep_nn" and x["exkurt"] != "nan"] or [0]))
    s.append("exk_pw " + r([f(x["exkurt"]) for x in pp if x["test"] == "pep_pw" and x["exkurt"] != "nan"] or [0]))
    s.append("varratio " + r([f(x["var_ratio"]) for x in pp if x["var_ratio"] != "nan"] or [1]))
    print(" | ".join(s))
