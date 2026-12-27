"""The calibrated market over 150, 600 and 1,800 seconds.

    python replication/tables/design/horizons.py EUR/USD=runs_usd.jsonl EUR/CHF=runs_chf.jsonl OUT.csv > horizons.md

Benefit under each measure, loss, loss per bp of the pool over the quoter and the ladder, and how many providers left
the pool.
"""
import csv, math, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); N = dict(reserve='pool', reserve_frozen='pool, capital held', dealer_of_last_resort='quoter', passive_book='ladder')
M = [('_rt2', '1, 2 units'), ('_rt20', '1, 20 units'), ('_rt2_filled', '1b, 2 units'), ('_rt20_filled', '1b, 20 units'), ('_latent', '2'), ('', '3'), ('_timed', '4')]
f = lambda x: float(x) if x not in ('', 'nan') else math.nan
n = lambda x, d=2: 'n/a' if not math.isfinite(x) else f'{x:,.{d}f}'
def ci(r, k, d=2):
    v, lo, hi = (f(r[k + s]) for s in ('', '_lo', '_hi'))
    return n(v, d) + (f' [{n(lo, d)}, {n(hi, d)}]' if math.isfinite(lo) else ' [no interval]' if math.isfinite(v) else '')
out = []
TMP = tempfile.mkdtemp()
for arg in sys.argv[1:-1]:
    pair, path = arg.split('='); base = f'{TMP}/base_{path.split("/")[-1]}'
    for a, b in ((path, base), (path.replace('.jsonl', '_tape.jsonl'), base.replace('.jsonl', '_tape.jsonl'))):
        with open(b, 'w') as g: g.writelines(l for l in open(a) if '"base@' in l[:80])
    R = []
    for w in (150, 600, 1800):
        c = f'{base}.{w}.csv'; subprocess.run([sys.executable, f'{HERE}/analyse.py', base, c, str(w)], check=True, stdout=subprocess.DEVNULL)
        for r in csv.DictReader(open(c)): r.update(pair=pair, window=w); R.append(r); out.append(r)
        os.remove(c)
    os.remove(base); os.remove(base.replace('.jsonl', '_tape.jsonl'))
    for s in sorted({r['setting'].split('@')[1] for r in R}, key=float):
        q = [r for r in R if r['setting'].split('@')[1].split('#')[0] == s]; print(f'\n## {pair}, shock {s}%, {q[0]["seeds"]} seeds\n')
        print('| Window, s | Design | Peak, bps | Loss | Provider exits | Pool capital withdrawn, % | ' + ' | '.join('Benefit ' + m for _, m in M) + ' |\n|' + '---|' * (6 + len(M)))
        for r in q:
            if r['arm'] == 'none': continue
            P = r['arm'] == 'reserve'
            print('| ' + ' | '.join([str(r['window']), N[r['arm']], ci(r, 'peak', 1), ci(r, 'loss', 0), ci(r, 'exits', 0) if P else '', ci(r, 'withdrawn_pct', 0) if P else ''] + [ci(r, 'benefit' + m) for m, _ in M]) + ' |')
        print('\nLoss per basis point, pool over the other design (above 1 the pool is dearer)\n\n| Window, s | Pool | Against | ' + ' | '.join(m for _, m in M) + ' |\n|' + '---|' * (3 + len(M)))
        for r in q:
            if r['arm'].startswith('reserve'):
                for t in ('quoter', 'ladder'): print(f"| {r['window']} | {N[r['arm']]} | {t} | " + ' | '.join(ci(r, f'ratio_{t}{m}') for m, _ in M) + ' |')
os.rmdir(TMP)
with open(sys.argv[-1], 'w', newline='') as g:
    w = csv.DictWriter(g, ['pair', 'window'] + [k for k in out[0] if k not in ('pair', 'window')]); w.writeheader(); w.writerows(out)
