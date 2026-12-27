"""Correlation of dealer inventories by the size of their own client flow.

    python replication/tables/dealer_inventories.py inventories.pickle     (written by runs/dealer_inventories.py)
"""
import pickle, sys
import numpy as np
R={r[0]:r for r in pickle.load(open(sys.argv[1],'rb'))}
def cc(X):
    ok=X.std(0)>1e-6
    return np.corrcoef(X[:,ok].astype(float).T)[np.triu_indices(ok.sum(),1)].mean() if ok.sum()>1 else np.nan
V={}
for (g,l,s),r in R.items(): V[g,l,s]=(cc(r[2][r[1]-150:r[1]+150]),cc(r[2][r[1]:r[1]+150]),r[3][r[1]:r[1]+150].max()/5,r[3].max()>0,r[4][100:r[1]].mean() if np.isfinite(r[4][100:r[1]]).all() else np.nan)
rng=np.random.default_rng(3); SS=sorted({s for *_,s in R})
def ci(x): x=np.asarray(x); x=x[np.isfinite(x)]; b=x[rng.integers(0,len(x),(10000,len(x)))].mean(1); return '%.3f [%.3f,%.3f] n=%d'%(x.mean(),*np.percentile(b,[2.5,97.5]),len(x))
for l in('crisis','calm'):
    for i,n in enumerate(('around','after','peak share out','any out','calm mean cost')):
        print(l,n,[ci([V[g,l,s][i] for s in SS]) for g in(0.,1.,4.)],'| 1-0',ci([V[1.,l,s][i]*1.-V[0.,l,s][i] for s in SS]),'| 4-0',ci([V[4.,l,s][i]*1.-V[0.,l,s][i] for s in SS]))
