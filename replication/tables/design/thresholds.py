"""Dealer thresholds against the size of the fall.

    python replication/tables/design/thresholds.py EUR/USD=usd_150.csv,usd_600.csv EUR/CHF=chf_150.csv,chf_600.csv > thresholds.md     (csv of analyse.py)
"""
import csv, sys, math
g = lambda r, k: float(r[k]) if r.get(k) not in (None, '', 'nan') else math.nan
def cell(r, k):
    v, lo, hi = g(r, k), g(r, k + '_lo'), g(r, k + '_hi')
    if not math.isfinite(v): return 'n/a'
    if not math.isfinite(lo): return f'{v:.2f} (unstable)'
    s = f'{v:.2f} [{lo:.2f}, {hi:.2f}]'
    return f'**{s}**' if hi < 1 else s
TH, SH = ('0.35', '0.7', '1.4', '2.8', '4.15'), ('1.2', '2.5', '5.0', '10.0', '14.4')
for a in sys.argv[1:]:
    name, files = a.split('=')
    for path, win in zip(files.split(','), (150, 600)):
        R = {(r['setting'], r['arm']): r for r in csv.DictReader(open(path))}
        if ('thr0.7@1.2', 'none') not in R: continue
        n = R['thr0.7@1.2', 'none']['seeds']
        print(f'## {name}, first {win} seconds, {n} seeds\n\nShare of dealer time spent out of the market in the market without a facility, per cent (dealers who left at least once in brackets)\n')
        head = '| Threshold | ' + ' | '.join(f'{s} %' for s in SH) + ' |\n|' + '---|' * 6
        print(head)
        for t in TH: print(f'| {t} | ' + ' | '.join(f"{g(R[f'thr{t}@{s}', 'none'], 'dealers_out_mean'):.0f} ({g(R[f'thr{t}@{s}', 'none'], 'dealers_ever_out'):.0f})" for s in SH) + ' |')
        for z in (2, 20):
            print(f'\nShare of seconds in which both the pool arm and the control quote {z} units, per cent\n\n' + head)
            for t in TH: print(f'| {t} | ' + ' | '.join(f"{g(R[f'thr{t}@{s}', 'reserve'], f'common{z}'):.0f}" for s in SH) + ' |')
        for tag in ('ladder', 'quoter'):
            for k in ('rt2', 'rt20', 'rt2_filled', 'rt20_filled'):
                note = ', seconds without a quote charged the highest round trip of the seed' if 'filled' in k else ', seconds in which both arms quote'
                print(f'\nPool over the {tag}, trades of {k[2:].split("_")[0]} units{note} (bold where the pool is cheaper with the whole interval below 1)\n\n' + head)
                for t in TH: print(f'| {t} | ' + ' | '.join(cell(R[f'thr{t}@{s}', 'reserve'], f'ratio_{tag}_{k}') for s in SH) + ' |')
        print()
        for arm, nm in (('reserve', 'pool'), ('passive_book', 'ladder'), ('dealer_of_last_resort', 'quoter')):
            print(f'\nLoss in quote units, then saving on 2 and on 20 units in basis points, {nm}\n\n' + head)
            for t in TH: print(f'| {t} | ' + ' | '.join('{:,.0f} / {:.2f} / {:.2f}'.format(*(g(R[f'thr{t}@{s}', arm], k) for k in ('loss', 'benefit_rt2', 'benefit_rt20'))) for s in SH) + ' |')
        print()
