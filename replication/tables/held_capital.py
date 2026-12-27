"""The pool with its capital held in place against the ladder.

    python replication/tables/held_capital.py panel_usd.jsonl panel_chf.jsonl > held.txt
"""
import collections, sys
import numpy as np
import measures as Q
P=sys.argv[1:]
rng=np.random.default_rng(11)
for p in P:
    D=collections.defaultdict(dict)
    for r in Q.rows(p,('none','reserve_frozen','reserve','passive_book')): D[r['cfg']][r['arm'],r['seed']]={w:{k:v for k,v in Q.window(r,w).items() if k!='trades'} for w in('0-150','0-600')}
    for c in sorted(D,key=lambda x:float(x[5:])):
        d=D[c]; ss=sorted({s for _,s in d}); I=rng.integers(0,len(ss),(2000,len(ss))); m=lambda v:(lambda v:np.r_[np.nanmedian(v),np.nanmedian(v[I],1)])(np.asarray(v,float))
        for w in('0-150','0-600'):
            for k in('rt2','rt20'):
                o=[]
                for fn in(Q.rt,Q.rtfill):
                    b={a:m([fn(d[a,s][w],d['none',s][w],k) for s in ss]) for a in('reserve_frozen','passive_book','reserve')}; L={a:m([d[a,s][w]['loss'] for s in ss]) for a in b}
                    q=L['reserve_frozen']/L['passive_book']*b['passive_book']/b['reserve_frozen']; lo,hi=np.nanquantile(q[1:],[.025,.975]); o.append('%.2f [%.2f, %.2f] saves %.2f / full pool %.2f / ladder %.2f'%(q[0],lo,hi,b['reserve_frozen'][0],b['reserve'][0],b['passive_book'][0]))
                print('usd' if Q.pair_of(p)=='EUR/USD' else 'chf',c[5:],w,k,'held/ladder',' || charged '.join(o))
