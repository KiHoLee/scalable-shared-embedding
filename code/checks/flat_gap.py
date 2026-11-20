"""SNR gap (dB) in TER between the flat-fading static entry (pm_figs.csv g1
static_L16) and each uncoded OMA variant (pm_oma15_uncoded.csv) at equal TER
(Section IV, 15-bit OMA). Usage: python3 flat_gap.py pm_figs.csv pm_oma15_uncoded.csv"""
import csv, math, sys
X=list(range(0,21,2))
st={int(r["snr_db"]):float(r["ser"]) for r in csv.DictReader(open(sys.argv[1])) if r["graph"]=="g1" and r["channel"]=="flat" and r["scheme"]=="static_L16"}
u={}
for r in csv.DictReader(open(sys.argv[2])):
    if r["channel"]=="flat": u.setdefault(r["scheme"],{})[int(r["snr_db"])]=float(r["ter"])
def snr_at(c,y):
    for a,b in zip(X,X[1:]):
        if c[a]>=y>=c[b]:
            return a+(b-a)*(math.log10(c[a])-math.log10(y))/(math.log10(c[a])-math.log10(c[b]))
for s,c in u.items():
    g=[]
    for x in X:
        z=snr_at(c,st[x])
        g.append(None if z is None else round(z-x,2))
    print(s,g)
