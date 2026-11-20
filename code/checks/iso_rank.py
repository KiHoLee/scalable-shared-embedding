"""Rank agreement of the cross-energy iota (Proposition 2) with simulated TER and SER.
Section III-B, rank correlations above 0.8. Output iso_rank.json, released as
data/pm/pm_iso_rank.json.
Inputs: data/pm/pm_boundov.csv (paper, BERT, R of the paper) and the
iso_sim csv of iso_check.py (pm_iso_sim_bert.csv, pm_iso_sim_gtr.csv joined).
Spearman with average ranks and Kendall tau-b, over the masks of one codebook, R, gain, SNR."""
import csv, sys, json, math, itertools
from collections import defaultdict

def ranks(x):
    o = sorted(range(len(x)), key=lambda i: x[i]); r = [0.0]*len(x); i = 0
    while i < len(o):
        j = i
        while j+1 < len(o) and x[o[j+1]] == x[o[i]]: j += 1
        for k in range(i, j+1): r[o[k]] = (i+j)/2+1
        i = j+1
    return r

def pearson(a, b):
    n=len(a); ma=sum(a)/n; mb=sum(b)/n
    sa=math.sqrt(sum((x-ma)**2 for x in a)); sb=math.sqrt(sum((y-mb)**2 for y in b))
    return sum((x-ma)*(y-mb) for x,y in zip(a,b))/(sa*sb) if sa>0 and sb>0 else float('nan')

def spearman(a,b): return pearson(ranks(a), ranks(b))

def kendall_b(a,b):
    nc=nd=ta=tb=0
    for i,j in itertools.combinations(range(len(a)),2):
        da=a[i]-a[j]; db=b[i]-b[j]
        if da==0 and db==0: continue
        if da==0: ta+=1
        elif db==0: tb+=1
        elif da*db>0: nc+=1
        else: nd+=1
    den=math.sqrt((nc+nd+ta)*(nc+nd+tb))
    return (nc-nd)/den if den>0 else float('nan')

def discordant_untied(a,b):
    """pairs with different iota whose error order is reversed"""
    bad=[]; n=0
    for i,j in itertools.combinations(range(len(a)),2):
        if abs(a[i]-a[j])<0.05: continue
        n+=1
        if (a[i]-a[j])*(b[i]-b[j])<0: bad.append((i,j))
    return n, bad

def analyse(groups, out, tag):
    res=[]
    for key, recs in sorted(groups.items()):
        io=[round(r['iota'],2) for r in recs]
        for met in ('ter','ser'):
            y=[r[met] for r in recs]
            n, bad = discordant_untied(io, y)
            zero=[y[i] for i in range(len(y)) if io[i]<0.05]; pos=[y[i] for i in range(len(y)) if io[i]>=0.05]
            res.append(dict(tag=tag, key=key, metric=met, n_masks=len(recs), spearman=spearman(io,y), kendall_b=kendall_b(io,y),
                            untied_pairs=n, reversed=[(recs[i]['mask'],recs[j]['mask']) for i,j in bad],
                            max_err_iota0=max(zero) if zero else None, min_err_iota_pos=min(pos) if pos else None,
                            iota0_all_below=(max(zero)<min(pos)) if zero and pos else None,
                            argmin_mask=recs[min(range(len(y)),key=lambda i:y[i])]['mask']))
    out += res

out=[]
# pm_boundov.csv
g=defaultdict(list)
for r in csv.DictReader(open(sys.argv[1])):
    if r['test']!='ser': continue
    g[('bert','R0paper',r['gain'],int(r['snr_db']))].append(dict(mask=r['mask'], iota=float(r['iota']), ter=float(r['sim']), ser=float(r['mc_sem'])))
analyse(g, out, 'pm_boundov')
if len(sys.argv)>2:
    g=defaultdict(list)
    for r in csv.DictReader(open(sys.argv[2])):
        g[(r['source'],'R'+r['rseed'],r['gain'],int(r['snr_db']))].append(dict(mask=r['mask'], iota=float(r['iota']), ter=float(r['ter']), ser=float(r['ser'])))
    analyse(g, out, 'iso_sim')
json.dump(out, open('iso_rank.json','w'), indent=1)
for o in out:
    print(o['tag'], o['key'], o['metric'], o['n_masks'], f"rho_s {o['spearman']:.3f} tau_b {o['kendall_b']:.3f}", f"rev {len(o['reversed'])}/{o['untied_pairs']}", o['reversed'][:4], 'iota0<all', o['iota0_all_below'], o['argmin_mask'])
