"""The market without a shock, the exits of the providers and the routing rules.

    python replication/tables/design/calm.py EUR/USD=runs_usd.jsonl EUR/CHF=runs_chf.jsonl > calm.md

A year has 252 days of 24 hours, as in tools/robustness/participation_grid.py.
"""
import json, sys, collections, numpy as np
YEAR = 252 * 86400.; rng = np.random.default_rng(0)
ROUTE = [('base', 'Calibrated routing'), ('route_noise0', 'No noise in the perceived cost'), ('route_cheapest', 'Always the cheaper venue'), ('route_fixed22', 'Fixed share of 22 per cent (placebo)'),
         ('route_fixed50', 'Fixed share of 50 per cent'), ('route_slow', 'Slow return of the latent price'), ('route_cheapest_slow', 'Cheaper venue and slow return')]
THR = {'EUR/USD': 'thr0.7', 'EUR/CHF': 'thr4.15'}
ARM = dict(reserve='pool', dealer_of_last_resort='quoter', passive_book='ladder')
def boot(x, f=np.median):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) < 20: return (np.nan,) * 3   # too few seeds for an interval
    return (float(f(x)), *np.quantile(f(x[rng.integers(0, len(x), (4000, len(x)))], axis=1), [.025, .975]))
s = lambda t, d: 'n/a' if not np.isfinite(t[0]) else f'{t[0]:,.{d}f} [{t[1]:,.{d}f}, {t[2]:,.{d}f}]'
def share(w):
    n = w['customer_routed'] - w['customer_refused']
    return 100 * w.get('volume_customer', 0.) / n if n > 0 else None
print('# The market without a shock, and other routing rules\n\nDevelopment seeds. Medians over seeds with 95 per cent bootstrap intervals, and means where the text says so.\n')
for a in sys.argv[1:]:
    pair, path = a.split('='); R = collections.defaultdict(dict)
    for l in open(path):
        r = json.loads(l)
        if 'error' not in r and (r['cfg'].endswith('@0.0') or r['cfg'].startswith(('route', 'base'))): R[r['cfg'], r['arm']][r['seed']] = r
        elif r['cfg'].startswith(THR[pair] + '@'): R['base@' + r['cfg'].split('@')[1], r['arm']].setdefault(r['seed'], r)   # the same setting
    cap = lambda r, n: r['windows'][n]['provider_capital'] + (r.get('wallets') or 0)
    get = lambda c, arm, n, f: [f(r['windows'][n], r) for r in R[c, arm].values() if n in r['windows']]
    ret = lambda n: (lambda w, r: 1e4 * w['provider_result'] / cap(r, n))
    print(f"## {pair}, {len(R['base@0.0', 'reserve'])} seeds\n\nCapital that leaves the pool without a shock, per cent of the reserves at the opening (a negative value is an inflow)\n\n| Window | No shock | " + ' | '.join(f'Fall of {x} %' for x in ('1.2', '5.0', '14.4')) + ' |\n|---|---|---|---|---|')
    out = lambda w, r: -100 * w['reserve_change']['withdrawals'] / w['provider_capital']
    for n in ('150', '600', '1800'): print(f'| {n} s | ' + ' | '.join(s(boot(get(f'base@{x}', 'reserve', n, out)), 1) for x in ('0.0', '1.2', '5.0', '14.4')) + ' |')
    print('\nResult of the capital in 1,800 seconds without a shock\n\n| Design | Result, quote units | Basis points of capital a year, median | The same, mean | Seeds with a gain, per cent |\n|---|---|---|---|---|')
    for arm, nm in ARM.items():
        v = get('base@0.0', arm, '1800', ret('1800'))
        print(f"| {nm} | {s(boot(get('base@0.0', arm, '1800', lambda w, r: w['provider_result'])), 2)} | {s(tuple(x * YEAR / 1800 for x in boot(v)), 0)} | {s(tuple(x * YEAR / 1800 for x in boot(v, np.mean)), 0)} | {100 * np.mean(np.array(v) > 1e-12):.0f} |")
    print('\nThe pool under other routing rules. The crisis share is the share of time in a fall that calm earnings can pay for, with a cost of capital of zero and with the calm return and the crisis loss at their medians.\n\n| Routing | Pool share of customer volume, calm | Calm result, bps a year, median | Calm result, bps a year, mean | Gain from customers, units | Loss to arbitrage after its fees, units | Leaves in 1,800 s, % | Loss in 150 s after 1.2 %, units | After 14.4 % | Crisis share at 1.2 %, per million |\n|' + '---|' * 10)
    for c, nm in ROUTE:
        if not R[c + '@0.0', 'reserve']: continue
        v = get(c + '@0.0', 'reserve', '1800', ret('1800')); m = np.median(v) / 1800
        L = {x: boot([-z for z in get(f'{c}@{x}', 'reserve', '150', lambda w, r: w['provider_result'])]) for x in ('1.2', '14.4')}
        q = np.median(get(f'{c}@1.2', 'reserve', '150', ret('150'))) / 150 if R[f'{c}@1.2', 'reserve'] else np.nan
        pi = 1e6 * m / (m - q) if m > 0 else 0.
        print(f"| {nm} | {s(boot(get(c + '@0.0', 'reserve', '1800', lambda w, r: share(w))), 1)} | {s(tuple(x * YEAR / 1800 for x in boot(v)), 0)} | {s(tuple(x * YEAR / 1800 for x in boot(v, np.mean)), 0)} | {s(boot(get(c + '@0.0', 'reserve', '1800', lambda w, r: w['fees']['customer'] - w['loss']['customer'])), 2)} | {s(boot(get(c + '@0.0', 'reserve', '1800', lambda w, r: w['loss']['arbitrage'] - w['fees']['arbitrage'])), 2)} | {s(boot(get(c + '@0.0', 'reserve', '1800', out)), 1)} | {s(L['1.2'], 0)} | {s(L['14.4'], 0)} | {pi:.0f} |")
    print()
