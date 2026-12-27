"""Cost of a trade and share of empty seconds by part of the window, and the exits of the providers.

    python replication/tables/quotes_by_window.py panel_usd.jsonl panel_chf.jsonl
"""
import collections, sys
import numpy as np
from measures import f, pair_of, rows
A=['none','reserve','reserve_frozen','dealer_of_last_resort','passive_book','passive_book_full']
P=sys.argv[1:]
for p in P:
    D=collections.defaultdict(list)
    for r in rows(p,A,('1.2','14.4')): D[r['cfg'],r['arm']].append({k:r[k] for k in('rt2','rt20','late_rt2','late_rt20','split','withdrawal','window')})
    for (c,a),R in sorted(D.items()):
        for k in('rt2','rt20'):
            M=np.array([np.r_[f(r[k]),f(r['late_'+k])] for r in R])/2; e=~np.isfinite(M); q=np.where(e,np.inf,M); med=np.quantile(q,.5,axis=0,method='lower')
            w=[(0,30),(30,150),(150,300),(300,600)]
            print(pair_of(p),c[5:],a[:16].ljust(16),k,'cost by window',' '.join('%.2f'%np.nanmedian(M[:,x:y]) for x,y in w),'| empty % ',' '.join('%.0f'%(100*e[:,x:y].mean()) for x,y in w),'| median path at 1,5,10,20,30,40,60,100,150,300,450,599:',' '.join('%.1f'%med[min(t,M.shape[1]-1)] for t in(1,5,10,20,30,40,60,100,150,300,450,599)))
        if R[0]['split']:
            for n in ('150','600'): print('     exits by',n,'median',np.median([r['split'][n]['exits'] for r in R]),'mean %.2f'%np.mean([r['split'][n]['exits'] for r in R]), {k:(round(float(np.median([v for v in (r['split'][n][k] for r in R) if v is not None])),1) if not isinstance(R[0]['split'][n][k],dict) else {q:round(float(np.median([r['split'][n][k].get(q,0) for r in R])),1) for q in R[0]['split'][n][k]}) for k in R[0]['split'][n] if k!='exits'})
        print('     withdrawal median %.2f'%np.median([r['withdrawal'] for r in R]))
