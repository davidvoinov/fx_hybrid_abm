"""The pool under other routing rules after a shock.

    python replication/tables/design/routing.py EUR/USD=usd_150.csv,usd_600.csv EUR/CHF=chf_150.csv,chf_600.csv > routing.md     (csv of analyse.py)
"""
import csv, sys, math
g = lambda r, k: float(r[k]) if r.get(k) not in (None, '', 'nan') else math.nan
f = lambda r, k, d=2: 'n/a' if not math.isfinite(g(r, k)) else f"{g(r, k):,.{d}f}" + (f" [{g(r, k + '_lo'):,.{d}f}, {g(r, k + '_hi'):,.{d}f}]" if math.isfinite(g(r, k + '_lo')) else ' (unstable)')
N = [('base', 'Calibrated routing'), ('route_fixed22', 'Fixed share of 22 per cent (placebo)'), ('route_fixed50', 'Fixed share of 50 per cent'), ('route_noise0', 'No noise in the perceived cost'),
     ('route_cheapest', 'Always the cheaper venue'), ('route_slow', 'Slow return of the latent price'), ('route_cheapest_slow', 'Cheaper venue and slow return')]
print('# The pool under other routing rules\n\nDevelopment seeds. Saving is half the fall in the round trip in basis points. Ratios are loss per basis point saved, pool over the other design, below 1 the pool is cheaper. In the filled measure a second without a quote is charged the highest round trip of the seed. Peak is the highest round trip for 2 units. Ladder and quoter do not depend on routing, except under slow return, which has its own runs of them.\n')
for a in sys.argv[1:]:
    pair, files = a.split('=')
    for path, w in zip(files.split(','), (150, 600)):
        R = {(r['setting'], r['arm']): r for r in csv.DictReader(open(path))}
        print(f'## {pair}, first {w} seconds\n\n| Routing, fall | Seeds | Capital at the opening | Peak | Loss | Saving, 2 units | Saving, 20 units | Over ladder, 2 | Over ladder, 20 | Over ladder, 2 filled | Over quoter, 2 |\n|' + '---|' * 11)
        for s in ('1.2', '5.0', '14.4'):
            for k, n in N:
                r = R.get((f'{k}@{s}', 'reserve'))
                if r: print(f"| {n}, {s} | {r['seeds']} | {g(r, 'pool_capital'):,.0f} | {f(r, 'peak', 1)} | {f(r, 'loss', 0)} | {f(r, 'benefit_rt2')} | {f(r, 'benefit_rt20')} | {f(r, 'ratio_ladder_rt2')} | {f(r, 'ratio_ladder_rt20')} | {f(r, 'ratio_ladder_rt2_filled')} | {f(r, 'ratio_quoter_rt2')} |")
        print()
