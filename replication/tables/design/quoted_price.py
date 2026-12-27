"""The price at which the quoter and the ladder quote, as a multiple of the matched round trip price.

    python replication/tables/design/quoted_price.py EUR/USD=usd_150.csv,usd_600.csv=2.3212 EUR/CHF=chf_150.csv,chf_600.csv=2.3019 > quoted_price.md     (csv of analyse.py)
"""
import csv, sys, math, collections
g = lambda r, k: float(r[k]) if r.get(k) not in (None, '', 'nan') else math.nan
def cell(r, k, d=2):
    v, lo, hi = g(r, k), g(r, k + '_lo'), g(r, k + '_hi')
    if not math.isfinite(v): return 'n/a'
    return f'{v:,.{d}f} [{lo:,.{d}f}, {hi:,.{d}f}]' if math.isfinite(lo) else f'{v:,.{d}f} (unstable)'
def side(r, k):
    lo, hi = g(r, k + '_lo'), g(r, k + '_hi')
    return 0 if not math.isfinite(lo) else -1 if hi < 1 else 1 if lo > 1 else 0
MULT = (0.5, 0.75, 1, 1.5, 2, 4, 8)
count = collections.defaultdict(collections.Counter); flips = []
out = []
for a in sys.argv[1:]:
    name, files, price = a.split('='); price = float(price)
    for path, win in zip(files.split(','), (150, 600)):
        R = {(r['setting'], r['arm']): r for r in csv.DictReader(open(path))}
        for s in ('1.2', '14.4'):
            row = lambda m, arm: R[f'base@{s}' if m == 1 else f'arm_price_x{m:g}@{s}', arm]
            p = R[f'base@{s}', 'reserve']
            out.append(f'\n## {name}, fall of {s} per cent, first {win} seconds, {p["seeds"]} seeds\n')
            out.append(f'Pool: loss {g(p, "loss"):,.0f}, saving {g(p, "benefit_rt2"):.2f} bp on 2 units and {g(p, "benefit_rt20"):.2f} on 20 (charged {g(p, "benefit_rt2_filled"):.2f} and {g(p, "benefit_rt20_filled"):.2f}), peak {g(p, "peak"):.1f} bp.\n')
            for arm, tag in (('passive_book', 'ladder'), ('dealer_of_last_resort', 'quoter')):
                out.append(f'\nLoss per basis point saved, pool over the {tag}. Below 1 the pool is cheaper.\n')
                out.append(f'| Price of the {tag}, bp | 2 units | 2 units, charged | Cheaper | 20 units | 20 units, charged | Cheaper | Loss | Saving 2 units, main / charged | Saving 20 units, main / charged | Peak, bp |\n|' + '---|' * 11)
                for m in MULT:
                    r = row(m, arm); v = {}
                    for z in (2, 20):
                        x, y = side(r, f'ratio_{tag}_rt{z}'), side(r, f'ratio_{tag}_rt{z}_filled')
                        none = all(g(r, f'benefit_rt{z}{e}_hi') < 0 for e in ('', '_filled'))
                        v[z] = 'no saving' if none else 'pool' if x == y == -1 else tag if x == y == 1 else 'open'
                        count[tag, win, z, s, name][m, v[z]] += 1
                    out.append(f'| {m * price:.2f} (x{m:g}) | ' + ' | '.join(f'{cell(r, f"ratio_{tag}_rt{z}")} | {cell(r, f"ratio_{tag}_rt{z}_filled")} | {v[z]}' for z in (2, 20))
                               + f' | {g(r, "loss"):,.0f} | {g(r, "benefit_rt2"):.2f} / {g(r, "benefit_rt2_filled"):.2f} | {g(r, "benefit_rt20"):.2f} / {g(r, "benefit_rt20_filled"):.2f} | {g(r, "peak"):.1f} |')
print('# The price at which the quoter and the ladder quote\n\nThe round trip price of both order book arms runs from half to eight times the matched price (2.3212 bp on EUR/USD, 2.3019 bp on EUR/CHF). The pool, the capital, the display and the market stay as in the base case. Seeds 42 to 141. Main reading: seconds in which both markets quote. Charged reading: a second without a quote costs the highest round trip of its seed. A design is named cheaper only when both readings agree with the whole 95 per cent interval on one side of 1. No saving means that the design makes these trades dearer than the market without a facility, so its loss buys nothing for them.\n')
print('## Who is cheaper, by price\n\n| Pair | Against | Seconds | Units | Fall | ' + ' | '.join(f'x{m:g}' for m in MULT) + ' |\n|' + '---|' * (5 + len(MULT)))
for (tag, win, z, s, name), c in sorted(count.items(), key=lambda x: (x[0][4] != 'EUR/USD', x[0][0], x[0][1], x[0][2], float(x[0][3]))):
    print(f'| {name} | {tag} | {win} | {z} | {s} | ' + ' | '.join(next(v for (k, v) in c if k == m) for m in MULT) + ' |')
print('\nRankings that turn against the matched price (both sides named):\n')
for (tag, win, z, s, name), c in sorted(count.items(), key=str):
    d = dict(k for k in c)
    for m in MULT:
        if {d[m], d[1]} == {'pool', tag}: print(f'- {name}, {s} per cent, {win} s, {z} units, against the {tag}: {d[1]} at x1, {d[m]} at x{m:g}')
print('\n'.join(out))
