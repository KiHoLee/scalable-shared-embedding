"""Supplementary checks of the isotropy statement of Section III-B: gamma of
the masks in every reversed pair, spread of the error of masks without overlap
over the five draws of R, margins per SNR. Reads the outputs of iso_check.py
and iso_rank.py in the working folder. They are released in data/pm as
iso_stats.json -> pm_iso_stats.json, iso_rank.json -> pm_iso_rank.json,
iso_train.json -> pm_iso_train_bert.json and iso_train_gtr.json ->
pm_iso_train_gtr.json (signed overlap gamma and cross-energy iota of every
trained entry, per codebook and draw of R), and iso_sim_all.csv joins
pm_iso_sim_bert.csv (iso_sim.csv) and pm_iso_sim_gtr.csv (iso_sim_gtr.csv)."""
import json, csv
from collections import defaultdict
K=json.load(open('iso_rank.json')); S=json.load(open('iso_stats.json'))
T=json.load(open('iso_train.json')); T.update(json.load(open('iso_train_gtr.json')))
gam_fixed={k:sum(v)/4 for k,v in S['bert']['gamma'].items()}
def gam(src,R,m):
    if m.startswith('trained'): return sum(T[f'{src}_{R}_{m}']['gamma'])/4
    return gam_fixed[m]
iot={}
for r in csv.DictReader(open('iso_sim_all.csv')): iot[(r['source'],'R'+r['rseed'],r['mask'])]=float(r['iota'])
bad=0; n=0
for x in K:
    if x['tag']!='iso_sim': continue
    src,R=x['key'][0],x['key'][1]
    for a,b in x['reversed']:
        n+=1
        hi,lo=(a,b) if iot[(src,R,a)]>iot[(src,R,b)] else (b,a)
        if not gam(src,R,hi)<gam(src,R,lo): bad+=1; print('exception',x['key'],x['metric'],hi,lo,gam(src,R,hi),gam(src,R,lo))
print('reversals',n,'with gamma(high iota) < gamma(low iota) in all but',bad)
rows=list(csv.DictReader(open('iso_sim_all.csv')))
g=defaultdict(dict)
for r in rows:
    if float(r['iota'])<0.05 and r['mask']!='trained_L16_paper':
        g[(r['source'],r['mask'],r['gain'],r['snr_db'])][r['rseed']]=(float(r['ter']),float(r['ser']))
for gain in ('fixed','rayleigh'):
    for snr in ('0','5','10','15','20'):
        sp=[max(v[s][0] for s in v)/min(v[s][0] for s in v) for k,v in g.items() if k[2]==gain and k[3]==snr and min(v[s][0] for s in v)>0]
        sps=[max(v[s][1] for s in v)/min(v[s][1] for s in v) for k,v in g.items() if k[2]==gain and k[3]==snr and min(v[s][1] for s in v)>0]
        print(gain,snr,'max TER spread over R %.3f SER %.3f'%(max(sp) if sp else float('nan'), max(sps) if sps else float('nan')))
for src in ('bert','gtr'):
  for gain in ('fixed','rayleigh'):
    for snr in (0,10):
      for met in ('ter','ser'):
        rs=[x for x in K if x['tag']=='iso_sim' and x['key'][0]==src and x['key'][2]==gain and x['key'][3]==snr and x['metric']==met]
        print(src,gain,snr,met,'min ratio best-overlapped/worst-no-overlap %.3f'%min(x['min_err_iota_pos']/x['max_err_iota0'] for x in rs))
