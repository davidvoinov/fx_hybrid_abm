"""One group of settings at a time, and EUR/CHF at the lower volatility.

    python replication/tables/settings_tables.py settings_usd.jsonl settings_usd.csv volatility_chf.csv tables_chf.csv > settings.md

The first file comes from runs/final_panel.py, the three tables from panel_tables.py. P marks an interval below 1,
where the pool is cheaper, L an interval above 1, = an interval that holds 1.
"""
import collections, csv, sys
import numpy as np
from measures import rows
def load(f,pair=None):
    d={}
    for r in csv.DictReader(open(f)):
        if pair and r['pair']!=pair: continue
        f0=r['fall'] if '+' in r['fall'] else str(float(r['fall']))
        d[f0,r['window'],r['measure'],r['pool'],r['against']]=r
    return d
RUNS,*T=sys.argv[1:]; S,V,C=load(T[0]),load(T[1]),load(T[2],'EUR/CHF')
un=collections.defaultdict(list)
for r in rows(RUNS,['none']): un[r['cfg'][4:]].append((r['unavailable'],r['q20_unavailable'],r['withdrawal']))
N={'14.4':'EUR/USD as calibrated','14.4+thr':'dealer withdrawal threshold','14.4+thrcore':'withdrawal and core thresholds','14.4+lp':'one fast dealer, leaving probability 0.65','14.4+liq':'liquidity shock 0.65','14.4+grid':'price tick and volatility 3.36%','14.4+match':'spread of the designs','14.4+opp':'no outside return for the providers','14.4+all':'all of these (the EUR/CHF model)'}
def g(d,f,w,m,a):
    r=d[f,w,m,'pool',a]; lo,hi=float(r['low95']),float(r['high95'])
    return f"{float(r['ratio']):.2f} [{lo:.2f}, {hi:.2f}]"+(' P' if hi<1 else ' L' if lo>1 else ' =')
o=[]
p=o.append
p('# Sensitivity on development seeds\n\nEach cell is the loss of the pool per basis point saved over the same figure of the other design, median and 95 per cent interval over seeds. Below 1 the pool is cheaper. P: the interval lies below 1. L: above 1, the ladder or the quoter is cheaper. =: undecided. Cost is the round trip on one venue, seconds without a quote are charged the highest round trip of the seed.\n')
cols=[('0-150','round trip, 2 units, filled'),('0-150','round trip, 20 units, filled'),('0-600','round trip, 2 units, filled'),('0-600','round trip, 20 units, filled')]
H='| 150 s, 2 units | 150 s, 20 units | 600 s, 2 units | 600 s, 20 units |'
for a,t in (('passive ladder','ladder'),('obliged quoter','quoter')):
    p(f'## One setting at a time, 14.4% fall, pool over {t}\n\nEach row takes the EUR/USD model and moves the named group to its EUR/CHF value.\n\n| Group moved {H}\n|---|---|---|---|---|')
    for k in N: p('| '+N[k]+' | '+' | '.join(g(S,k,w,m,a) for w,m in cols)+' |')
    p('')
p('## Market without a facility, 14.4% fall, first 150 s\n\n| Group moved | seconds without a quote, 2 units | 20 units | peak share of dealers out |\n|---|---|---|---|')
for k in N:
    x=np.array(un[k],float); p(f'| {N[k]} | {100*x[:,0].mean():.0f}% | {100*x[:,1].mean():.0f}% | {100*np.median(x[:,2]):.0f}% |')
p('')
for a,t in (('passive ladder','ladder'),('obliged quoter','quoter')):
    p(f'## EUR/CHF at volatility 1.71% (development seeds) against 3.36% (final seeds), pool over {t}\n\n| Fall, volatility {H}\n|---|---|---|---|---|')
    for f in ('1.2','2.5','5.0','7.5','10.0','14.4'):
        for d,v in ((C,'3.36%'),(V,'1.71%')): p(f'| {f}%, {v} | '+' | '.join(g(d,f,w,m,a) for w,m in cols)+' |')
    p('')
print('\n'.join(o))
