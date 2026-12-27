"""Peak, decay and persistence of the round trip of 2 units.

    python replication/tables/recovery.py panel_usd.jsonl fall_1.2 [venue_usd.jsonl]

Decay is a log linear fit from the peak on the deviation from the calm median, with values below zero set to zero, as in
tools/robustness/facility_arms.py. The third file comes from final_panel.py --venues and adds the quotes of the
dealers alone.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from AgentBasedModel.metrics.resilience import decay_rate_from_peak as fit
f = lambda v: np.array([np.nan if x is None else x for x in v], float); rng = np.random.default_rng(11)
A = ['none', 'reserve', 'reserve_frozen', 'dealer_of_last_resort', 'passive_book']; N = dict(zip(A, ('no facility', 'pool', 'pool, capital held', 'obliged quoter', 'passive ladder')))
def stats(win, base):
    v = win[np.isfinite(win)]
    if v.size < 8 or not np.isfinite(base) or base <= 0: return dict(peak=np.nan, k=np.nan, r2=np.nan, ex=np.nan)
    q = fit([max(0., (x - base) / base * 100) for x in v], 0, horizon=v.size)
    return dict(peak=v.max(), k=q['decay_rate_per_step'], r2=q['decay_r_squared'], ex=np.maximum(0, v - base).mean())
D = {}
for l in open(sys.argv[1]):
    if f'"{sys.argv[2]}"' not in l[:45]: continue
    r = json.loads(l)
    if 'error' in r or r['arm'] not in A: continue
    D[r['arm'], r['seed']] = stats(f(r['rt2']), r['base'])
ss = [s for s in sorted({s for _, s in D}) if all((a, s) in D for a in A)]
def ci(d): d = np.asarray(d, float); d = d[np.isfinite(d)]; b = d[rng.integers(0, d.size, (10000, d.size))].mean(1); return f'{d.mean():+.4f} [{np.quantile(b, .025):+.4f}, {np.quantile(b, .975):+.4f}] n={d.size}' if d.size > 1 else f'n={d.size}'
def table(D, ss, title):
    print(f'\n## {title}, {sys.argv[2]}, seeds {len(ss)}')
    for a in A:
        g = lambda k: np.array([D[a, s][k] for s in ss]); k = g('k'); ok = np.isfinite(k)
        print(f"  {N[a]:20s} median peak {np.nanmedian(g('peak')):8.2f} bp   decay fitted on {ok.sum()} of {len(ss)} seeds, median rate {np.nanmedian(k) if ok.any() else np.nan:.4f}, median R2 {np.nanmedian(g('r2')) if ok.any() else np.nan:.2f}   mean excess {np.nanmedian(g('ex')):.2f} bp")
    for a in A[1:]:
        print(f"  {N[a]:20s} minus control: peak {ci([D[a, s]['peak'] - D['none', s]['peak'] for s in ss])}   decay {ci([D[a, s]['k'] - D['none', s]['k'] for s in ss])}")
table(D, ss, 'Best round trip on one venue')
print('\n## Similar initial peaks, within 25 per cent of the control on the same seed')
for a in A[1:]:
    t = [s for s in ss if abs(D[a, s]['peak'] / D['none', s]['peak'] - 1) <= .25]
    print(f'  {N[a]:20s} {len(t)} seeds', '' if len(t) < 30 else 'decay minus control ' + ci([D[a, s]['k'] - D['none', s]['k'] for s in t]), '(fewer than 30, not possible)' if len(t) < 30 else '')
if len(sys.argv) > 3:
    V, best, gap, G = {}, {}, {}, {}
    for l in open(sys.argv[3]):
        r = json.loads(l)
        if 'error' in r: continue
        d, fa, k = f(r['dealers2']), f(r['facility2']), (r['arm'], r['seed']); b = f(r['dealers2_before']); b = b[np.isfinite(b)]
        V[k] = stats(d, np.median(b) if b.size else np.nan)
        dd, ff = np.where(np.isfinite(d), d, np.inf), np.where(np.isfinite(fa), fa, np.inf); m = np.isfinite(dd) & (dd <= ff); best[k] = m.mean()
        G[k] = stats(np.where(m, d, np.nan), np.median(b) if b.size else np.nan)
        gap[k] = [np.nanmean(np.abs(f(r[q]))) if np.isfinite(f(r[q])).any() else np.nan for q in ('gap', 'pool_gap')]
    sv = [s for s in sorted({s for _, s in V}) if all((a, s) in V for a in A)]
    table(V, sv, 'Quotes of the dealers alone, all seconds'); table(G, sv, 'Quotes of the dealers, only seconds in which they give the best price')
    print('\n## Share of seconds in which the dealers give the best price, and mean distance from the latent price in bp (book mid, pool mid)')
    for a in A: print(f"  {N[a]:20s} {100 * np.mean([best[a, s] for s in sv]):.0f}%   book {np.nanmedian([gap[a, s][0] for s in sv]):.1f}   pool {np.nanmedian([gap[a, s][1] for s in sv]) if a.startswith('reserve') else float('nan'):.1f}")
