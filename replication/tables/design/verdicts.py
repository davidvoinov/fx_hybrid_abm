"""How many settings lead to each ranking.

    python replication/tables/design/verdicts.py OUT.csv TITLE > verdicts.md     (csv of analyse.py)

The table counts how many settings of each group leave the pool dearer than, cheaper than, or not separated
from the quoter and the ladder by loss per basis point of benefit. A setting counts as dearer
or cheaper only when the whole 95% bootstrap interval is on one side of 1. 'unclear' is an
interval that contains 1, 'undefined' a median loss or benefit that is not positive or changes
sign in more than 5% of the bootstrap draws. A setting that gives the same numbers as the base
case or as a setting already counted, because its limit is never reached, is left out."""
import csv, sys, math, collections
from pathlib import Path
R = [r for r in csv.DictReader(open(sys.argv[1])) if not r['setting'].startswith(('thr0', 'thr1', 'thr2', 'thr4', 'route_')) and r['setting'].split('@')[1].split('#')[0] in ('1.2', '5.0', '14.4')]; f = lambda x: float(x) if x not in ('', 'nan') else math.nan
M = [('_rt2', '1, 2 units'), ('_rt20', '1, 20 units'), ('_rt2_filled', '1b, 2 units'), ('_rt20_filled', '1b, 20 units'), ('_latent', '2'), ('', '3'), ('_timed', '4')]
G = [('B', ('ladder_', 'quoter_share')), ('C', ('pool_capital', 'displayed', 'expected')), ('D', ('arb_',)), ('E', ('ref_',)),
     ('F1', ('patience', 'adjust', 'losslimit', 'loose', 'option')), ('F2', ('dealer_', 'persist', 'contagion', 'routing')),
     ('G', ('flat', 'linear', 'quadratic', 'threshold'))]
NAME = dict(B='order book display', C='matching rule', D='arbitrage', E='reference price', F1='provider rules', F2='market assumptions', G='fees')
print(f'# {sys.argv[2]}\n\n' + ' '.join(__doc__.split('(csv of analyse.py)')[1].split()) + '\n\nEach cell reads dearer / unclear / cheaper / undefined.\n')
for s in sorted({r['setting'].split('@')[1].split('#')[0] for r in R}, key=float):
    for tag in ('quoter', 'ladder'):
        rows = []; total = [[0] * 4 for _ in M]; count = 0
        same = lambda r: tuple(r[k + m] for m, _ in M for k in ('loss_per_bp', f'ratio_{tag}'))
        base = next(r for r in R if r['setting'] == f'base@{s}' and r['arm'] == 'reserve')
        seen = {same(base), same(next(r for r in R if r['setting'] == f'base@{s}' and r['arm'] == ('dealer_of_last_resort' if tag == 'quoter' else 'passive_book')))}
        for g, p in G:
            q = [r for r in R if r['setting'].startswith(p) and r['setting'].split('@')[1].split('#')[0] == s]
            other = 'dealer_of_last_resort' if tag == 'quoter' else 'passive_book'
            # one row per comparison: the pool's row where the setting has one, else that of the other design
            byset = collections.defaultdict(dict)
            for r in q: byset[r['setting'].split('#')[0]][r['arm']] = r
            use = [d.get('reserve') or d.get(other) for k, d in byset.items()
                   if (g != 'C' or f'_{tag}@' in k) and (g != 'B' or k.startswith(tag))]
            use = [r for r in use if r and not (same(r) in seen or seen.add(same(r)))]
            if not use: continue
            cell = []
            count += len(use)
            for i, (m, _) in enumerate(M):
                c = [0] * 4
                for r in use:
                    v, lo, hi = (f(r[f'ratio_{tag}{m}{e}']) for e in ('', '_lo', '_hi'))
                    c[3 if not math.isfinite(lo) else 0 if lo > 1 else 2 if hi < 1 else 1] += 1
                total[i] = [a + b for a, b in zip(total[i], c)]
                cell.append(' / '.join(map(str, c)))
            rows.append(f'| {NAME[g]} | {len(use)} | ' + ' | '.join(cell) + ' |')
        if rows:
            rows.append(f'| All | {count} | ' + ' | '.join(' / '.join(map(str, c)) for c in total) + ' |')
            print(f'## Shock {s}%, pool against the {tag}\n\n| Group | Settings | ' + ' | '.join(n for _, n in M) + ' |\n|' + '---|' * (2 + len(M)) + '\n' + '\n'.join(rows) + '\n')
