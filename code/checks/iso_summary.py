"""Numbers of the isotropy statement of Section III-B (eigenvalues of the second
moment, rank correlations). Output iso_summary.json, released as
data/pm/pm_iso_summary.json. Reads iso_stats.json, iso_rank.json,
iso_ref.json, iso_sim_all.csv (working folder)."""
import json, csv
from collections import defaultdict
S=json.load(open('iso_stats.json')); K=json.load(open('iso_rank.json')); F=json.load(open('iso_ref.json'))
out={}
for src,r in S.items():
    o={}
    o['mean_norm']=r['mean_norm']; o['mean_norm_sq']=r['mean_norm_sq']
    e=r['eig_second_moment']; o['eig_min']=e['min']; o['eig_max']=e['max']; o['eig_spread']=e['spread']; o['eig_frac_08_125']=e['frac_in_08_125']
    o['q_p05_p50_p95']=r['q_quantiles_p_05_50_95']; o['top3_tokens_q']=[(t['tok'],round(t['q'],3),round(t['p'],4)) for t in r['top10_tokens'][:3]]
    o['q_along_top_eigvec']=r['top_dir_q_weighted_by_proj']; o['q_along_bottom_eigvec']=r['bottom_dir_q_weighted_by_proj']
    o['z_checks']=(r['z_mean_norm'], r['z_second_moment_dev_maxabs'])
    o['diag_range_over_R']=(min(x['diag_min'] for x in r['R'].values()), max(x['diag_max'] for x in r['R'].values()))
    o['diag_R0']=(r['R']['0']['diag_min'], r['R']['0']['diag_max'])
    o['eig_invariant_over_R']=max(x['eig_max'] for x in r['R'].values())-min(x['eig_max'] for x in r['R'].values())
    c2=[(k,R,rho,c[f'c2_rel_dev_rho{rho}']) for R,x in r['R'].items() for k,c in x['c2'].items() for rho in ('0.0','0.7','0.9')]
    o['c2_maxdev_all']=max(c2,key=lambda t:abs(t[3]))
    o['c2_maxdev_rho0']=max([t for t in c2 if t[2]=='0.0'],key=lambda t:abs(t[3]))
    o['c2_maxdev_excl_fullrand']=max([t for t in c2 if t[0]!='full_rand'],key=lambda t:abs(t[3]))
    o['c2_formula_maxabs_uniform']=max(abs(c['c2_formula_dev_rho0']) for x in r['R'].values() for k,c in x['c2'].items() if k not in ('full_rand','trained_L16_paper'))
    o['c2_mc_vs_closed_max']=max(abs(c['c2_mc_rho0']/c['c2_rho0.0']-1) for x in r['R'].values() for k,c in x['c2'].items())
    # anisotropy alone: full overlap (R invariant)
    def rng(key, masks, field='pairs_unmasked_nn'):
        vals=[x[field][m][key] for x in r['R'].values() for m in masks if m in x[field] and x[field][m][key]]
        return (min(v['q05'] for v in vals), max(v['q95'] for v in vals), min(v['med'] for v in vals), max(v['med'] for v in vals))
    o['full_rsig_q05_q95_med']=rng('r_sig',['full_alt','full_equal'])
    o['full_arg10_q05_q95_med']=rng('arg_10',['full_alt','full_equal'])
    o['full_arg0']=rng('arg_0',['full_alt','full_equal'])
    o['rnu_all_q05_q95']=rng('r_nu',['mix_i0.5','mix_i1','mix_i2','pair_opp','pair_same','full_alt','full_rand','full_equal'])
    o['partial_rsig_haar_q05_q95']=(min(r['haar_avg_256'][m]['r_sig']['q05'] for m in ('mix_i0.5','mix_i1','mix_i2','pair_opp','pair_same')),
                                    max(r['haar_avg_256'][m]['r_sig']['q95'] for m in ('mix_i0.5','mix_i1','mix_i2','pair_opp','pair_same')))
    o['haar_arg10_all_q05_q95']=(min(v['arg_10']['q05'] for v in r['haar_avg_256'].values()), max(v['arg_10']['q95'] for v in r['haar_avg_256'].values()))
    o['comb_rxi_fixedR']=rng('r_xi',['comb']); o['comb_rxi_masked_nn']=rng('r_xi',['comb'],'pairs_masked_nn')
    o['trained_rxi_masked_nn_R0']=r['R']['0']['pairs_masked_nn']['trained_L16_paper']['r_xi']['med']
    o['comb_arg10_fixedR']=rng('arg_10',['comb'])
    o['sphere_ref_comb']=F['comb']; o['sphere_ref_pair']=F['pair']
    o['pair_rxi_fixedR']=rng('r_xi',['pair_opp'])
    # ranks
    for met in ('ter','ser'):
        rs=[x for x in K if x['tag']=='iso_sim' and x['key'][0]==src and x['metric']==met]
        o[f'spearman_{met}']=(min(x['spearman'] for x in rs), max(x['spearman'] for x in rs))
        o[f'kendall_{met}']=(min(x['kendall_b'] for x in rs), max(x['kendall_b'] for x in rs))
        o[f'reversed_max_{met}']=max(len(x['reversed']) for x in rs); o[f'untied_{met}']=sorted(set(x['untied_pairs'] for x in rs))
        o[f'iota0_all_below_{met}']=all(x['iota0_all_below'] for x in rs)
        o[f'worst_ratio_{met}']=max(x['max_err_iota0']/x['min_err_iota_pos'] for x in rs)
        o[f'reversed_pairs_{met}']=sorted({tuple(sorted(p)) for x in rs for p in x['reversed']})
        o[f'n_cases_{met}']=len(rs)
    out[src]=o
bo=[x for x in K if x['tag']=='pm_boundov']
out['pm_boundov']={m:dict(spearman=(min(x['spearman'] for x in bo if x['metric']==m),max(x['spearman'] for x in bo if x['metric']==m)),
                       all_below=all(x['iota0_all_below'] for x in bo if x['metric']==m)) for m in ('ter','ser')}
json.dump(out,open('iso_summary.json','w'),indent=1)
for k,v in out.items():
    print('=====',k)
    for kk,vv in v.items(): print(' ',kk,vv)
