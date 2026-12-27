"""Saving of the pool against a ladder with the same loss.

    python replication/tables/equal_loss.py impact_usd.jsonl [more files] --window 0-600 [--filled]

Reads pools and ladders of several sizes from runs/final_panel.py after falls of 1.2 and 14.4 per cent. At the loss of
each pool the saving of the ladder is read off the curve of the ladders, linear in the log of the loss.
"""
import argparse, collections
import numpy as np
import measures as Q
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('files', nargs='+'); parser.add_argument('--window', default='0-150', choices=('0-150', '150-600', '0-600'))
parser.add_argument('--filled', action='store_true', help='charge seconds without a quote the highest round trip of the seed')
o = parser.parse_args(); W, P = o.window, o.files
POOLS=['pool_x0.125','pool_x0.25','pool_x0.5','reserve']; LADS=['ladder_d12','ladder_d25','ladder_d60','passive_book']
D=collections.defaultdict(dict)
for p in P:
    for r in Q.rows(p,POOLS+LADS+['none'],('1.2','14.4')): D[r['cfg']].setdefault((r['arm'],r['seed']),Q.window(r,W))
for c in sorted(D,key=lambda x:float(x[5:])):
    d=D[c]; ss=[s for s in sorted({s for _,s in d}) if all((a,s) in d for a in POOLS+LADS+['none'])]; ix=np.random.default_rng(11).integers(0,len(ss),(4000,len(ss)))
    m=lambda v:(lambda v:np.r_[np.nanmedian(v),np.nanmedian(v[ix],1)])(np.asarray(v,float)); ci=lambda x:(x[0],*np.nanquantile(x[1:],[.025,.975]))
    L={a:m([d[a,s]['loss'] for s in ss]) for a in POOLS+LADS}; print(f'\n## {P[0]} {c[5:]}% window {W} seeds {len(ss)}')
    b={k:{a:m([(Q.rtfill if o.filled else Q.rt)(d[a,s],d['none',s],k) for s in ss]) for a in POOLS+LADS} for k in('rt2','rt20')}
    for a in POOLS+LADS: print('  %-14s loss %.0f [%.0f, %.0f]  saving 2: %.2f [%.2f, %.2f]  20: %.2f [%.2f, %.2f]'%(a,*ci(L[a]),*ci(b['rt2'][a]),*ci(b['rt20'][a])))
    for k in('rt2','rt20'):
        for a in POOLS:
            g=np.full(4001,np.nan)
            for i in range(4001):
                x=np.array([L[l][i] for l in LADS]); y=np.array([b[k][l][i] for l in LADS]); j=np.argsort(x); x,y=x[j],y[j]
                if x[0]>0 and np.isfinite(y).all() and x[0]<=L[a][i]<=x[-1]*1.1: g[i]=b[k][a][i]-np.interp(np.log(L[a][i]),np.log(x),y)
            if np.isfinite(g[1:]).mean()<.95 or not np.isfinite(g[0]): print('   ',k,a,'outside the losses of the ladders'); continue
            q=ci(g); print('    %s %-11s pool minus ladder at equal loss %.2f bp [%.2f, %.2f] %s'%(k,a,*q,'pool' if q[1]>0 else 'ladder' if q[2]<0 else 'level'))
