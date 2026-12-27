"""Loss per basis point saved, by fall, window, measure and design.

    python replication/tables/panel_tables.py panel_usd.jsonl panel_chf.jsonl OUT.csv > OUT.txt

Reads the rows of runs/final_panel.py. A file belongs to EUR/USD when its name holds usd. Medians over seeds, the
intervals come from 4,000 draws of the seeds. Measures ending in filled charge a second without a quote the
highest round trip of the seed.
"""
import collections, csv, json, sys
import numpy as np
import measures as Q
A = sys.argv[1:]
f, rng = Q.f, np.random.default_rng(11)
NAME = dict(reserve='pool', reserve_frozen='pool, capital held', dealer_of_last_resort='obliged quoter', passive_book='passive ladder',
            passive_book_full='ladder, full display', passive_book_quarter='ladder, quarter capital', reserve_eqloss='pool at the loss of the ladder')
KEEP = ('arm', 'rt2', 'rt20', 'gap', 'trades', 'late_rt2', 'late_rt20', 'late_trades', 'window', 'late', 'split', 'withdrawal', 'unavailable', 'q20_unavailable', 'rt1000', 'quoted_share')
M = [('round trip, 2 units', lambda a, z: Q.rt(a, z, 'rt2')), ('round trip, 20 units', lambda a, z: Q.rt(a, z, 'rt20')), ('latent price', lambda a, z: Q.real(a, z, True)),
     ('round trip, 2 units, filled', lambda a, z: Q.rtfill(a, z, 'rt2')), ('round trip, 20 units, filled', lambda a, z: Q.rtfill(a, z, 'rt20')),
     ('own book mid', lambda a, z: Q.real(a, z, False)), ('round trip at customer trades', Q.timed)]
out = csv.writer(open(A[-1], 'w')); out.writerow('pair fall window measure design seeds saving low high loss loss_low loss_high pool against ratio low95 high95'.split())
for path in A[:-1]:
    D = collections.defaultdict(dict); pair = Q.pair_of(path)
    for l in open(path):
        r = json.loads(l)
        if 'error' not in r: D[r['cfg']][r['arm'], r['seed']] = {k: r[k] for k in KEEP}
    for c in sorted(D, key=lambda x: (float(x.split('_')[1].split('+')[0]), x)):
        d, fall = D[c], c.split('_')[1]; arms = [a for a in NAME if any(x == a for x, _ in d)]
        ss = [s for s in sorted({s for _, s in d}) if all((a, s) in d for a in arms + ['none'])]; I = rng.integers(0, len(ss), (4000, len(ss)))
        def m(v): v = np.asarray(v, float); return np.r_[np.nanmedian(v), np.nanmedian(v[I], 1)]
        ci = lambda x: (x[0], *np.nanquantile(x[1:], [.025, .975]))
        print(f'\n## {pair} {fall}%  seeds {len(ss)}')
        for a in arms: print(f'  {NAME[a]:32s} 1,000 units quoted {100*np.mean([np.isfinite(f(d[a,s]["rt1000"])).mean() for s in ss]):.1f}% of the time, median round trip {np.nanmedian([np.nanmean(f(d[a,s]["rt1000"])) if np.isfinite(f(d[a,s]["rt1000"])).any() else np.nan for s in ss]):.1f} bp')
        for w in ('0-150', '150-600', '0-600'):
            X = {(a, s): Q.window(d[a, s], w) for a in arms for s in ss}; Z = {s: Q.window(d['none', s], w) for s in ss}
            L = {a: m([X[a, s]['loss'] for s in ss]) for a in arms}
            print(f'  -- seconds {w}   loss ' + ', '.join(f'{NAME[a]} {L[a][0]:.0f}' for a in arms))
            for name, fn in M:
                b = {a: m([fn(X[a, s], Z[s]) for s in ss]) for a in arms}; row = []
                for p in ('reserve', 'reserve_eqloss'):
                    for a in ('dealer_of_last_resort', 'passive_book', 'passive_book_full', 'passive_book_quarter'):
                        if p not in arms or a not in arms: continue
                        q = ci((L[p] / L[a]) * (b[a] / b[p])); ok = min(L[p][0], L[a][0], b[p][0], b[a][0]) > 0
                        out.writerow([pair, fall, w, name, NAME[a], len(ss), *np.round(ci(b[a]), 3), *np.round(ci(L[a]), 1), NAME[p], NAME[a], *(np.round(q, 3) if ok else ('no ratio', '', ''))])
                        if a not in ('passive_book_full', 'passive_book_quarter'): row.append(('%s/%s %.2f [%.2f, %.2f]' % ('pool' if p == 'reserve' else 'eq pool', NAME[a].split()[1], *q)) if ok else f"{'pool' if p == 'reserve' else 'eq pool'}/{NAME[a].split()[1]} no ratio")
                    if p in arms: out.writerow([pair, fall, w, name, NAME[p], len(ss), *np.round(ci(b[p]), 3), *np.round(ci(L[p]), 1), '', '', '', '', ''])
                print('    %-31s saving ' % name + ' '.join('%.2f' % b[a][0] for a in arms) + ' | ' + ' | '.join(row))
