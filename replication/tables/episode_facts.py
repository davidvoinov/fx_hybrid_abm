"""Every number of the final block that the article quotes for one design, pair and fall.

    python replication/tables/episode_facts.py panel_usd.jsonl panel_chf.jsonl facts.json

Means and medians over seeds with 95 per cent intervals from 10,000 draws: peak, cost, loss, saving in money, state of
the dealer book, exits and withdrawals of the providers, loss by source. facts.json is read by article_tables.py.
"""
import json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import AgentBasedModel.metrics.resilience as R
from measures import FALLS as FALL, MAIN as A, loss, panel
rng=np.random.default_rng(5); I=None
def mean(v):
    v=np.asarray(v,float); b=np.nanmean(v[I],1); return [float(np.nanmean(v)),*map(float,np.quantile(b,[.025,.975])),int(np.isfinite(v).sum())]
def med(v):
    v=np.asarray(v,float); b=np.nanmedian(v[I],1); return [float(np.nanmedian(v)),*map(float,np.nanquantile(b,[.025,.975])),int(np.isfinite(v).sum())]
def cost(t):   # realised cost against the mid of the same book, as facility_arms.py
    t=t[(t[:,2]>0)&np.isfinite(t[:,4])&np.isfinite(t[:,3])]
    return float((t[:,2]*t[:,1]*(t[:,3]-t[:,4])/t[:,4]*1e4).sum()/t[:,2].sum()) if len(t) else np.nan
def decay(d):
    v=d['rt2']; v=v[np.isfinite(v)]; b=d['base']
    if not b or v.size<8: return np.nan,np.nan
    q=R.decay_rate_from_peak([max(0.,(x-b)/b*100) for x in v],0,horizon=v.size); return q['decay_rate_per_step'],q['decay_r_squared']
def rec(d,target):
    v=d['rt2'];v=v[np.isfinite(v)];s=np.convolve(v,np.ones(5)/5,'valid');c=int(np.argmax(s));h=np.nonzero(s[c:]<=target)[0];return float(h[0]) if h.size else float(s.size-c)
def tgt(d):
    v=d['rt2'];v=v[np.isfinite(v)];s=np.convolve(v,np.ones(5)/5,'valid');return d['base']+.5*(s.max()-d['base'])
def money(z,a):   # saving in quote units on the customer trades of the market without a facility
    m=n=0.; b=0.
    for t,sd,q,px,mid,lat,_ in z['trades']:
        k='rt2' if q<=5 else 'rt20'; x,y=a[k][int(t)],z[k][int(t)]; b+=q
        if np.isfinite(x) and np.isfinite(y): n+=q*lat; m+=q*lat*(y-x)/2e4
    return m,n,b
if __name__=='__main__':
    F={}
    for p in ('usd','chf'):
        D=panel(dict(usd=sys.argv[1],chf=sys.argv[2])[p]); G=F[p]={}
        SEEDS=sorted({s for _,_,s in D})
        if I is None: I=rng.integers(0,len(SEEDS),(10000,len(SEEDS)))
        for c in FALL:
            g=G[c]={}; arms=sorted({a for f,a,_ in D if f==c}); g['arms']=arms
            d=lambda a:[D[c,a,s] for s in SEEDS]; Z=d('none')
            for a in arms:
                X=d(a); q=g[a]={}
                for k in ('peak','mean','excess','q20_peak','q20_mean','q20_excess','withdrawal','gap_mean','gap_absmax','unavailable','q20_unavailable'): q[k]=mean([np.nan if x[k] is None else x[k] for x in X]); q[k+'_med']=med([np.nan if x[k] is None else x[k] for x in X])
                for k in ('peak','mean','excess'): q['d_'+k]=mean([x[k]-z[k] for x,z in zip(X,Z)])
                q['cost']=mean([cost(x['trades']) for x in X]); q['d_cost']=mean([cost(x['trades'])-cost(z['trades']) for x,z in zip(X,Z)])
                q['calm']=med([x['calm']['result'] for x in X]); q['calm_pct']=med([100*x['calm']['result']/x['calm']['capital'] if x['calm']['capital'] else np.nan for x in X])
                q['loss']=med([loss(x['window']) for x in X])
                cap=lambda w:(w['book_facility_capital'] if w['book_facility_capital'] else w['lp_opening_capital']+w['lp_wallet_capital'])
                q['capital']=med([cap(x['window']) for x in X]); q['loss_pct']=med([100*loss(x['window'])/952002 for x in X]); q['calm_pctK']=med([100*x['calm']['result']/952002 for x in X])
                w=[x['window'] for x in X]
                q['vol_customer']=med([x['trades'][:,2].sum() for x in X]); q['value_customer']=med([(x['trades'][:,2]*x['trades'][:,5]).sum() for x in X])
                q['share_facility']=med([100*(x['trades'][x['trades'][:,6]==1,2].sum())/max(1e-9,x['trades'][:,2].sum()) for x in X])
                q['share_facility_mean']=mean([100*(x['trades'][x['trades'][:,6]==1,2].sum())/max(1e-9,x['trades'][:,2].sum()) for x in X])
                q['maxtrade']=float(max(x['trades'][:,2].max() for x in X if len(x['trades']))); q['ntrades']=med([len(x['trades']) for x in X])
                for n in ('100.0','300.0','600.0'): q['filled'+n]=float(100*np.mean([x['quoted_share'][n] for x in X]))
                for k in ('rt2','rt20','rt1000'): q['filled_'+k]=float(100*np.mean([np.isfinite(x[k]).mean() for x in X])); q['late_empty_'+k]=float(100*np.mean([np.isnan(x['late_'+k]).mean() for x in X])) if k!='rt1000' else None
                q['cost1000']=med([np.nanmean(x['rt1000']) if np.isfinite(x['rt1000']).any() else np.nan for x in X])
                q['above5']=float(100*np.mean([np.mean(np.nan_to_num(x['rt2'],nan=1e9)>5) for x in X])); q['gapabs']=med([np.nanmean(np.abs(x['gap'])) if np.isfinite(x['gap']).any() else np.nan for x in X])
                q['gapsigned']=med([np.nanmean(x['gap']) if np.isfinite(x['gap']).any() else np.nan for x in X])
                pk=lambda x:np.nanmax(np.r_[x['rt2'],x['late_rt2']]); q['peak600']=med([pk(x) for x in X])
                q['path2']=[float(v) for v in np.nanmedian(np.array([np.r_[x['path_before'][-20:],x['rt2']] for x in X]),0)]
                dr=np.array([decay(x) for x in X]); q['decay_n']=int(np.isfinite(dr[:,0]).sum()); q['decay_med']=float(np.nanmedian(dr[:,0])); q['r2']=float(np.nanmedian(dr[:,1])); q['_d']=dr[:,0]
                q['rec']=mean([rec(x,tgt(z))-rec(z,tgt(z)) for x,z in zip(X,Z)])
                m=[money(z,x) for x,z in zip(X,Z)]; q['money']=med([t[0] for t in m]); q['base_units']=med([t[2] for t in m]); q['notional']=med([t[1] for t in m]); q['bps_trades']=med([1e4*t[0]/t[1] if t[1] else np.nan for t in m])
                q['loss_per_money']=[q['loss'][0]/q['money'][0]] if q['money'][0]>0 else None
                if a!='none' and q['money'][0]>0:
                    l=np.array([loss(x['window']) for x in X]); mm=np.array([t[0] for t in m]); b=np.median(l[I],1)/np.median(mm[I],1); q['loss_per_money']+= [float(v) for v in np.quantile(b,[.025,.975])]
                if X[0]['split']:
                    for n in ('150','600'):
                        sp=[x['split'][n] for x in X]
                        q['wd'+n]=med([-100*t['change']['withdrawals']/t['opening'] for t in sp]); q['exits'+n]=mean([t['exits'] for t in sp]); q['exitseeds'+n]=float(100*np.mean([t['exits']>0 for t in sp])); q['exits_med'+n]=float(np.median([t['exits'] for t in sp])); q['full5'+n]=float(100*np.mean([t['exits']>=5 for t in sp]))
                        for k in ('customer','arbitrage'):
                            q[k+'_loss'+n]=med([t['loss'][k] for t in sp]); q[k+'_fee'+n]=med([t['fees'][k] for t in sp])
                        q['fees'+n]=med([sum(t['fees'].values()) for t in sp]); q['gross'+n]=med([sum(t['loss'].values()) for t in sp])
                        q['arbshare'+n]=med([100*(t['loss']['arbitrage']-t['fees']['arbitrage'])/(sum(t['loss'].values())-sum(t['fees'].values())) for t in sp])
                        q['opening'+n]=med([t['opening'] for t in sp])
                    q['arb_vol']=med([t['arbitrage_volume_base'] for t in w]); q['cus_vol']=med([t['amm_customer_volume_base'] for t in w]); q['arb_volshare']=med([100*t['arbitrage_share_of_amm_execution'] for t in w])
            P={a:np.array([x['peak'] for x in d(a)],float) for a in A}; E={a:np.array([x['excess'] for x in d(a)],float) for a in A}
            C={a:np.array([cost(x['trades']) for x in d(a)],float) for a in A}; Q={a:np.array([x['mean'] for x in d(a)],float) for a in A}
            h=g['contrast']={}
            for n,l,r in (('quoting','dealer_of_last_resort','none'),('schedule','reserve_frozen','dealer_of_last_resort'),('flight','reserve','reserve_frozen'),('total','reserve','none')):
                h[n]=dict(peak=mean(P[l]-P[r]),excess=mean(E[l]-E[r]),cost=mean(C[l]-C[r]),quoted=mean(Q[l]-Q[r]),decay=mean(g[l]['_d']-g[r]['_d']))
            for nm,V in (('peak',P),('excess',E)):
                x=V['dealer_of_last_resort']-V['none']; y=V['reserve']-V['none']; b=np.mean(x[I],1)/np.mean(y[I],1); g['share_'+nm]=[float(100*x.mean()/y.mean()),*(float(v) for v in 100*np.quantile(b,[.025,.975]))]
            g['similar']={}
            for a in A[1:]:
                k=np.abs(P[a]/P['none']-1)<=.25; dd=(g[a]['_d']-g['none']['_d'])[k]; dd=dd[np.isfinite(dd)]; g['similar'][a]=dict(n=int(k.sum()),nfit=int(dd.size),diff=None if k.sum()<30 else [float(dd.mean()),*(float(v) for v in np.quantile(rng.choice(dd,(10000,dd.size)).mean(1),[.025,.975]))])
            if 'reallocation_175' in arms:
                u,v=d('reallocation_175'),d('reserve_175'); g['realloc']=dict(peak=mean([a['peak']-b['peak'] for a,b in zip(u,v)]),cost=mean([cost(a['trades'])-cost(b['trades']) for a,b in zip(u,v)]))
            for a in arms: g[a].pop('_d')
            # refused requests
            g['refused']={a:float(np.mean([sum(x['refused'].get('clob',{}).values()) for x in d(a)])) for a in A}
        del D
    json.dump(F,open(sys.argv[3],'w'))
