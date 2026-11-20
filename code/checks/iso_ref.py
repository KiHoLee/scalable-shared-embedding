"""Isotropic reference: ||xi||^2/||Delta||^2 for Delta uniform on the sphere in d = 64
and the masks of iso_check.py (comb: 4 on 16 dims; mix: a^2 on 16, b^2 on 48; pair: 2 on 32).
Isotropic reference for pm_iso_summary.json (Section III-B)."""
import numpy as np, json, math
rng=np.random.default_rng(0)
d=64; n=200000
X=rng.standard_normal((n,d)); X/=np.linalg.norm(X,axis=1,keepdims=True)
out={}
w=np.zeros(d); w[0::4]=4.0
r=(X**2*w).sum(1); out['comb']=np.quantile(r,[0.05,0.5,0.95]).tolist()
w=np.zeros(d); w[0::2]=2.0
r=(X**2*w).sum(1); out['pair']=np.quantile(r,[0.05,0.5,0.95]).tolist()
print(json.dumps(out))
json.dump(out,open('iso_ref.json','w'),indent=1)
