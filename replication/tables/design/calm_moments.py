"""Moments of the calm market against published figures.

    python replication/tables/design/calm_moments.py EUR/USD=moments_usd/moments.jsonl EUR/CHF=moments_chf/moments.jsonl OUT.csv > calm_moments.md     (rows of runs/calm_moments.py)
"""
import json, sys, csv, collections, numpy as np
P = [('Amount at the best bid, base units (mean)', 'best_bid', 2, dict(zip(('EUR/USD', 'EUR/CHF'), ('USD 7.19 million', 'USD 4.38 million')))),
     ('Amount at the best bid, base units (median)', 'best_bid_median', 2, {}),
     ('Impact of net flow over one minute, bps per unit', 'impact_minute', 4, {'EUR/USD': '0.055 (Berger et al.), 0.0243 (Hasbrouck and Levich)', 'EUR/CHF': '0.0391 (Hasbrouck and Levich)'}),
     ('R squared of that regression', 'impact_minute_r2', 3, {}),
     ('Permanent impact of one unit, bps', 'impact_permanent', 4, {'EUR/USD': 'about 0.1 (Chaboud et al.)'}),
     ('Order flow autocorrelation, one minute', 'flow_ac_minute', 3, {'EUR/USD': '0.196 (Berger et al.)'}),
     ('Order flow autocorrelation, one second', 'flow_ac_second', 3, {}), ('Order sign autocorrelation, trade to trade', 'flow_sign_ac', 3, {}),
     ('Return autocorrelation, one second', 'return_ac_second', 3, {}), ('Return autocorrelation, one minute', 'return_ac_minute', 3, {}),
     ('Quoted spread, bps', 'spread', 3, {}), ('Volatility of the mid over one minute, bps', 'vol_minute_mid', 3, {}), ('Volatility of the latent price over one minute, bps', 'vol_minute_fair', 3, {}),
     ('Volatility of the latent price over one second, bps', 'vol_second_fair', 3, {}), ('Volume traded, units a second', 'book_volume_per_second', 3, {}),
     ('Volume over a full day, EUR billion', 'day', 1, {'EUR/USD': 'below 77, all pairs (EBS)'})]
out = []
print('# Moments of the calm market without an acceptance test\n\nSeeds 42 to 141, one hour of one second periods after a warm up of 400, no shock. Means over 100 seeds with 95 per cent intervals. One base unit is about EUR 1 million.\n')
for a in sys.argv[1:-1]:
    pair, path = a.split('='); D = collections.defaultdict(list)
    for l in open(path): r = json.loads(l); r['day'] = 86.4 * r['book_volume_per_second']; D[r['arm']].append(r)
    print(f'## {pair}\n\n| Moment | Published | Without a facility | With the pool present |\n|---|---|---|---|')
    for name, k, d, pub in P:
        c = []
        for arm in ('none', 'reserve'):
            x = np.array([r[k] for r in D[arm]], float); m, h = x.mean(), 1.96 * x.std(ddof=1) / len(x) ** .5
            c.append(f'{m:.{d}f} [{m-h:.{d}f}, {m+h:.{d}f}]'); out.append([pair, name, pub.get(pair, ''), arm, len(x), f'{m:.6g}', f'{m-h:.6g}', f'{m+h:.6g}'])
        print(f'| {name} | {pub.get(pair, "")} | ' + ' | '.join(c) + ' |')
    print()
w = csv.writer(open(sys.argv[-1], 'w', newline='')); w.writerow('pair moment published market seeds mean low95 high95'.split()); w.writerows(out)
