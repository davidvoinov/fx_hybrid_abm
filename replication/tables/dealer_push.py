"""Result of a trader who pushes the dealer price and sells to the pool, in EUR million per attempt.

    python replication/tables/dealer_push.py push_usd.jsonl [more files]     (rows of runs/dealer_push.py)
"""
import json,sys,numpy as np
SIZES=(0.5,0.75,0.9,0.95,'left10','left5','left1','all')
def boot(m,stat=np.mean,n=10000):
    g=np.random.default_rng(1); m=np.asarray(m,float); d=stat(m[g.integers(0,len(m),(n,len(m)))],axis=1); return stat(m),*np.percentile(d,(2.5,97.5))
for f in sys.argv[1:]:
    R=[json.loads(l) for l in open(f)]; bad=[r for r in R if 'error' in r]; print('\n',f,len(R),'errors',len(bad),*{r['error'] for r in bad})
    R=[r for r in R if 'error' not in r]; T={r['seed']:r for r in R if r['size']==0}; seeds=sorted(T)
    print('  capital at the push, median EUR m %.0f'%(np.median([t['capital'] for t in T.values()])/100),'left',max(abs(r['left']) for r in R))
    for z in SIZES:
        v={(r['seed'],r['side']):r for r in R if r['size']==z}
        S=[s for s in seeds if (s,1) in v and (s,-1) in v]
        per=lambda k:np.array([[(v[s,d][k]-T[s][k])/100 for d in(1,-1)] for s in S])
        q=list(v.values()); j=[r['jump_bps'] for r in q if r['jump_bps'] is not None]
        print(f"  {z}: seeds {len(S)} bought {np.mean([r['bought'] for r in q]):.0f} ({min(r['bought'] for r in q):.0f}-{max(r['bought'] for r in q):.0f}) paid {np.mean([r['paid_bps'] for r in q]):.1f} bp, mid moves {np.mean(j) if j else float('nan'):.0f} bp (median {np.median(j) if j else float('nan'):.0f}), centre moved in {100*np.mean([r['centre_second'] is not None for r in q]):.0f}% by {np.mean([r['centre_bps'] for r in q]):.0f}")
        for k in('pool_150','pool_300','pool_600','trader','fast'):
            x=per(k); a=boot(x.mean(1)); b=boot(x.mean(1),np.median)
            print(f"     {k:9s} mean {a[0]:6.2f} [{a[1]:6.2f},{a[2]:6.2f}]  median {b[0]:6.2f} [{b[1]:6.2f},{b[2]:6.2f}]  up {x[:,0].mean():6.2f} down {x[:,1].mean():6.2f}  share<0 {100*(x<0).mean():3.0f}%  worst {x.min():.2f} best {x.max():.2f}")
