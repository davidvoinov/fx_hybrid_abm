"""One table for each group and shock.

    python replication/tables/design/group_tables.py OUT.csv TITLE > group_tables.md     (csv of analyse.py)
"""
import csv, sys, math
rows = [r for r in csv.DictReader(open(sys.argv[1])) if not r['setting'].startswith(('thr0', 'thr1', 'thr2', 'thr4', 'route_', 'arm_price')) and r['setting'].split('@')[1].split('#')[0] in ('1.2', '5.0', '14.4')]; N = dict(none='no facility', reserve='pool', reserve_frozen='pool, capital held', dealer_of_last_resort='quoter', passive_book='ladder')
G = [('Base case', ('base',)), ('Displayed size and levels', ('ladder_share', 'ladder_asnow', 'quoter_share')), ('Matching rules', ('pool_capital', 'displayed_depth', 'expected_loss')),
     ('Arbitrage', ('arb_',)), ('Reference price errors', ('ref_',)), ('Liquidity providers of the pool', ('patience', 'losslimit', 'adjust', 'option', 'loose')),
     ('Dealers, routing and flow', ('dealer_', 'contagion', 'routing', 'persist')), ('Fees', ('linear', 'quadratic', 'threshold', 'flat'))]
M = [('rt2', '1, 2 units'), ('rt20', '1, 20 units'), ('rt2_filled', '1b, 2 units'), ('latent', '2'), ('own', '3'), ('timed', '4'), ('rt20_filled', '1b, 20 units')]
v = lambda r, k: float(r[k]) if r.get(k) not in (None, '', 'nan') else math.nan
def num(x, d): return 'n/a' if not math.isfinite(x) else f'{x:,.{d}f}'
def ci(r, k, d=2): return num(v(r, k), d) if not math.isfinite(v(r, k + '_lo')) else f"{num(v(r, k), d)} [{num(v(r, k + '_lo'), d)}, {num(v(r, k + '_hi'), d)}]"
key = lambda m: '' if m == 'own' else '_' + m
print(f'# {sys.argv[2]}\n')
used = set()
for title, stems in G:
    for shock in ('1.2', '5.0', '14.4'):
        sel = [r for r in rows if r['setting'].split('@')[1].split('#')[0] == shock and r['setting'].startswith(stems)]
        used |= {id(r) for r in sel}
        if not sel: continue
        print(f'## {title}, shock {shock}%\n')
        print('| Setting | Design | Seeds | Peak, bps | Loss | Refused, % | ' + ' | '.join('Benefit ' + n for _, n in M) + ' |\n|' + '---|' * (6 + len(M)))
        for r in sel:
            b = [num(v(r, 'benefit' + key(m)), 2) if r['arm'] != 'none' else '' for m, _ in M]
            print('| ' + ' | '.join([r['setting'].split('@')[0], N[r['arm']], f"{r['measurable']}/{r['seeds']}" if r['arm'] != 'none' else r['seeds'], ci(r, 'peak', 1), num(v(r, 'loss'), 0) if r['arm'] != 'none' else '', num(v(r, 'refused'), 0)] + b) + ' |')
        print('\nLoss per basis point of benefit, pool divided by the other design. Above 1 the pool is dearer.\n')
        print('| Setting | Changed design | Against | ' + ' | '.join(n for _, n in M) + ' |\n|' + '---|' * (3 + len(M)))
        for r in sel:
            for t in ('quoter', 'ladder'):
                x = [ci(r, f'ratio_{t}{key(m)}') for m, _ in M]
                if any(y != 'n/a' for y in x): print(f"| {r['setting'].split('@')[0]} | {N[r['arm']]} | {t} | " + ' | '.join(x) + ' |')
        print()
left = {r['setting'] for r in rows if id(r) not in used}; assert not left, left
