"""Other charges for a second without a quote.

    python replication/tables/empty_seconds.py panel_usd.jsonl panel_chf.jsonl

rules charges the highest round trip of the seed in the two arms compared, common the highest over all designs, and
control the highest of the market without a facility.
"""
import collections, sys
import numpy as np
from measures import f, pair_of, rows, window
P=sys.argv[1:]
A=('none','reserve','reserve_frozen','passive_book','dealer_of_last_resort'); rng=np.random.default_rng(11)
def sav(a,z,top): return np.mean(np.where(np.isfinite(z),z,top)-np.where(np.isfinite(a),a,top))/2
for p in P:
    D=collections.defaultdict(dict)
    for r in rows(p,A): D[r['cfg']][r['arm'],r['seed']]={w:(lambda x:dict(rt2=f(x['rt2']),rt20=f(x['rt20']),loss=x['loss']))(window(r,w)) for w in('0-150','0-600')}
    for c in sorted(D,key=lambda x:float(x[5:])):
        d=D[c]; ss=sorted({s for _,s in d}); I=rng.integers(0,len(ss),(2000,len(ss))); m=lambda v:(lambda v:np.r_[np.nanmedian(v),np.nanmedian(v[I],1)])(np.asarray(v,float))
        for w in('0-150','0-600'):
            for k in('rt2','rt20'):
                mx=lambda a,s:np.nanmax(np.r_[d[a,s][w][k],-1]); o=[]
                tops=dict(rules=lambda a,s:max(mx(a,s),mx('none',s)),common=lambda a,s:max(mx(x,s) for x in A),control=lambda a,s:mx('none',s))
                for n,t in tops.items():
                    for riv in('passive_book','dealer_of_last_resort'):
                        b={a:m([sav(d[a,s][w][k],d['none',s][w][k],t(a,s)) for s in ss]) for a in('reserve',riv)}; L={a:m([d[a,s][w]['loss'] for s in ss]) for a in b}
                        q=L['reserve']/L[riv]*b[riv]/b['reserve']; lo,hi=np.nanquantile(q[1:],[.025,.975]); o.append('%s/%s %.2f [%.2f,%.2f]%s'%(n,riv[:4],q[0],lo,hi,' POOL' if hi<1 else ' other' if lo>1 else ' open'))
                print(pair_of(p),c[5:],w,k,' | '.join(o),'| median top none %.0f pool %.0f ladder %.0f quoter %.0f'%tuple(np.median([mx(a,s) for s in ss]) for a in('none','reserve','passive_book','dealer_of_last_resort')))
