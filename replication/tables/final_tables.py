"""Tables of the final block as plain text, from the same functions as article_tables.py.

    RESULTS=results python replication/tables/final_tables.py > final_tables.md
"""
import re
import article_tables as A

FALLS = ['Fall ' + c for c in A.FALL]; FOUR = [f'{p} {c}' for p in A.PAIR.values() for c in ('1.2', '14.4')]
RATIO = 'Cells: provider loss per basis point of customer saving, pool over the named design. Below 1 the pool is cheaper.'
BLOCK = lambda *k: [f'{f}: {x}' for f in FOUR for x in k]
T = [
 ('Loss and saving by size of the fall', '150 seconds, medians, loss in quote units, saving in basis points. Dealers out: peak share withdrawn when there is no facility, per cent.',
  ['Pair', 'Fall', 'Dealers out', 'Loss pool', 'Loss quoter', 'Loss ladder'] + [f'Saving {n} units {d}' for n in (2, 20) for d in ('pool', 'quoter', 'ladder')], A.shocksize),
 ('Pool against each order book arm', RATIO + ' Seconds without a quote are left out before the slash and charged at the maximum of the seed after it. P, L or Q marks the cheaper design where all four readings agree.',
  ['Pair', 'Against', 'Seconds, units'] + FALLS, A.ranking),
 ('Pool against the ladder, all readings', RATIO + ' Impact is a move of the latent price by 0.04 basis points per unit bought.',
  ['Pair', 'Seconds', 'Units', 'Fall', 'No impact, left out', 'No impact, charged', 'Impact, left out', 'Impact, charged', 'Cheaper in all'], lambda: A.full('L')),
 ('Pool against the quoter, all readings', 'Columns as in the table above.',
  ['Pair', 'Seconds', 'Units', 'Fall', 'No impact, left out', 'No impact, charged', 'Impact, left out', 'Impact, charged', 'Cheaper in all'], lambda: A.full('Q')),
 ('Saving read off trades at the latent price', RATIO + ' 150 seconds. p: the pool saves nothing, o: the order book arm saves nothing.',
  ['Settings, against', 'Impact'] + FALLS, A.latent),
 ('Saving read off the mid of the own dealer book', RATIO + ' 150 seconds, no impact.', ['Settings, against'] + FALLS, A.midmeasure),
 ('State of the dealer book', 'N no facility, P pool, Q quoter, L ladder. Distance of the mid from the latent price in basis points over 150 seconds, median. Dealers out in per cent, median of the peak. No quote is the share of 600 seconds without a round trip for 20 units, in per cent, mean.',
  ['Pair', 'Fall'] + [f'{k} {a}' for k in ('Distance', 'Dealers out', 'No quote') for a in 'NPQL'], A.state),
 ('Each facility against no facility', 'EUR/USD, fall of 1.2 per cent, mean differences in basis points.', ['Design', 'Peak round trip', 'Realised cost', 'Quoted cost'], A.arms),
 ('Calm earnings and crisis loss', 'EUR/USD, fall of 1.2 per cent, medians, quote units and per cent of the capital.',
  ['Design', 'Calm', 'Crisis', 'Calm, per cent', 'Crisis, per cent', 'Calm windows per crisis'], A.earnings),
 ('Loss and saving in millions of euros', '150 seconds, medians.', ['Design'] + BLOCK('loss', 'saving', 'ratio'), A.euro),
 ('Large trades', '150 seconds. Columns 300 and 1,000: per cent of seconds in which one venue can fill a round trip of that size. Cost: median round trip for 1,000 units, basis points.',
  ['Design'] + BLOCK('300', '1,000', 'cost'), A.large),
]

def plain(x):
    x = re.sub(r'\\shortstack\{(.*?)\\\\ (.*)\}', r'\1 \2', x.strip()); x = re.sub(r'\$\^\{(\w)\}\$', r' \1', x)
    for a, b in (('\\quad', ''), ('\\text{none}', 'none'), ('{,}', ''), ('\\(', ''), ('\\)', ''), ('\\ ', ' '), ('$', ''), ('+', '')): x = x.replace(a, b)
    return re.sub(r'\s+', ' ', x.replace(',', ', ')).strip()

print('# Tables of the final block\n\nSeeds 40042 to 40341, both pairs, falls in per cent. Brackets hold 95 per cent bootstrap intervals over whole seeds.\n')
for title, note, head, table in T:
    print(f'## {title}\n\n{note}\n\n| ' + ' | '.join(head) + ' |\n|' + '---|' * len(head)); pair, last = None, None
    for line in table().split('\n'):
        s = re.search(r'\\textit\{(EUR/\w+)', line)
        if s: pair = s[1]; continue
        if ' & ' not in line: continue
        c = [plain(x) for x in re.split(r'\s*&\s*', re.sub(r'\\\\(\[\d+pt\])?\s*$', '', line))]
        if pair: c = [pair] + c
        for i, h in enumerate(head[:3]):   # a label is written once in LaTeX, here in every row
            if not c[i] and last and h in ('Pair', 'Against', 'Settings, against', 'Seconds', 'Units'): c[i] = last[i]
        assert len(c) == len(head), (title, c); assert not re.search(r'[\\{}$]', ' '.join(c)), c
        print('| ' + ' | '.join(c) + ' |'); last = c
    print()
