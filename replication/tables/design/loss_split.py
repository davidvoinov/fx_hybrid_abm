"""Who trades against each design and what each of them gains, medians over seeds.

    python replication/tables/design/loss_split.py 150 EUR/USD=runs_usd.jsonl EUR/CHF=runs_chf.jsonl > loss_split.md

The calibrated case comes from the base rows and, where a seed has none, from the threshold grid at the calibrated
threshold, which is the same setting.
"""
import json, sys, collections, numpy as np
W = sys.argv[1]; THR = {'EUR/USD': 'thr0.7', 'EUR/CHF': 'thr4.15'}
who = lambda k: 'own' if k.startswith('hit') else dict(Trader='block', Fundamentalist='directional', Random='others', FastRecyclerLP='fast', MarketMaker='dealers')[k.split('|')[1]]
COL = [('directional', 'Directional customers'), ('others', 'Other customers'), ('block', 'Sale that opens the shock'), ('fast', 'Fast providers'), ('dealers', 'Dealers'), ('own', "Design's own orders")]
m = lambda v: float(np.median([x for x in v])) if len(v) else np.nan
print(f'# Loss by counterparty in the first {W} seconds\n\nDevelopment seeds. Units: base units for volume, quote units for losses and fees. Trades are valued at the latent price when they happen, minus signs are gains. All cells are separate medians over seeds, so the parts of a row need not sum to its total.\n')
pool, book, shares = [], [], []
for a in sys.argv[2:]:
    pair, path = a.split('='); R = collections.defaultdict(dict)
    for l in open(path):
        r = json.loads(l)
        if 'error' in r or W not in r['windows']: continue
        c, s = r['cfg'].split('@')
        if c == 'base' and s != '0.0' or c == THR[pair]: R[s, r['arm']].setdefault(r['seed'], r)
    for s in sorted({k[0] for k in R}, key=float):
        q = [r['windows'][W] for r in R[s, 'reserve'].values()]
        o = np.array([w['provider_capital'] for w in q])
        f = lambda g: m([g(w) for w in q])
        pool.append(f"| {pair}, {s} | {len(q)} | {f(lambda w: w['volume_customer']):,.0f} | {f(lambda w: w['volume_arbitrage']):,.0f} | {f(lambda w: w['loss']['customer']):,.0f} | {f(lambda w: w['loss']['arbitrage']):,.0f} | {f(lambda w: w['fees']['customer']):.1f} | {f(lambda w: w['fees']['arbitrage']):.1f} | " +
            ' | '.join(f"{f(lambda w: -100 * w['reserve_change'][k] / w['provider_capital']):.{d}f}" for k, d in (('trading', 3), ('arbitrage', 2), ('repricing', 1), ('withdrawals', 0))) + ' |')
        shares.append(f"| {pair}, {s} | pool | {f(lambda w: -w['provider_result']):,.0f} | {f(lambda w: 100 * w['loss']['customer'] / (w['loss']['customer'] + w['loss']['arbitrage'])):.0f} | {f(lambda w: 100 * w['loss']['arbitrage'] / (w['loss']['customer'] + w['loss']['arbitrage'])):.0f} | {f(lambda w: w['stock_loss']):,.0f} |")
        for arm, nm in (('passive_book', 'ladder'), ('dealer_of_last_resort', 'quoter')):
            T = []
            for r in R[s, arm].values():
                w = r['windows'][W]; d = {k: [0., 0.] for k, _ in COL}
                for k, (vol, x) in w['taken_by'].items(): e = d[who(k)]; e[0] += vol; e[1] += x
                T.append((d, -w['provider_result'], w['stock_loss']))
            assert all(abs(sum(e[1] for e in d.values()) - L) < 1e-3 * max(1, abs(L)) for d, L, _ in T)
            book.append(f'| {pair}, {s} | {nm} | {len(T)} | ' + ' | '.join(f'{m([d[k][0] for d, _, _ in T]):,.0f}' for k, _ in COL) + ' | ' + ' | '.join(f'{m([d[k][1] for d, _, _ in T]):,.0f}' for k, _ in COL) + f' | {m([L for _, L, _ in T]):,.0f} |')
            share = lambda ks: m([100 * sum(d[k][1] for k in ks) / L for d, L, _ in T])
            shares.append(f"| {pair}, {s} | {nm} | {m([L for _, L, _ in T]):,.0f} | {share(('directional', 'others', 'block')):.0f} | none | {m([x for *_, x in T]):,.0f} |")
print('## Pool\n\n| Settings, fall | Seeds | Volume, customers | Volume, arbitrage | Loss, customers | Loss, arbitrage | Fees, customers | Fees, arbitrage | Fall in reserves %, customers | Arbitrage | Repricing | Withdrawals |\n|' + '---|' * 12 + '\n' + '\n'.join(pool))
print('\n## Ladder and quoter\n\nNo fee columns and no withdrawals exist for these two designs.\n\n| Settings, fall | Design | Seeds | ' + ' | '.join('Volume, ' + n.lower() for _, n in COL) + ' | ' + ' | '.join('Loss, ' + n.lower() for _, n in COL) + ' | Loss, all |\n|' + '---|' * 16 + '\n' + '\n'.join(book))
print('\n## Shares and the stock of base\n\nThe opening sale of the shock counts as a customer trade. What is missing to 100 per cent went to fast providers and dealers. The last column values the base units in stock and is no part of the loss.\n\n| Settings, fall | Design | Loss net of fees | To customers, % | To arbitrage, % | Fall in value of the stock |\n|---|---|---|---|---|---|\n' + '\n'.join(shares))
