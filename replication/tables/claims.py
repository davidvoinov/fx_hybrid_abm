"""Which design the paper may name as cheaper.

    python replication/tables/claims.py tables_usd.csv,impact_tables_usd.csv,impactmid_tables_usd.csv tables_chf.csv,...

Each argument joins the table without a price impact and the tables with it (panel_tables.py). A cheaper design is
named when both versions and both counts of the seconds without a quote agree with the whole interval on one side of 1.
"""
import csv,sys
def rd(p): return {(r['pair'],r['fall'],r['window'],r['measure'],r['against']):r for r in csv.DictReader(open(p)) if r['pool']=='pool' and r['against']} if p else {}
def side(r):
    if not r or r['ratio']=='no ratio': return '-'
    return 'pool' if float(r['high95'])<1 else 'rival' if float(r['low95'])>1 else 'open'
P={};I={}
for a in sys.argv[1:]:
    x,y=a.split(',',1); P.update(rd(x)); [I.update(rd(z)) for z in y.split(',')]
sh=lambda r:'%5.2f [%.2f, %.2f]'%tuple(float(r[k]) for k in('ratio','low95','high95')) if r and r['ratio']!='no ratio' else '-'
for ag in('passive ladder','obliged quoter'):
    print('\nPOOL AGAINST',ag)
    for pair in('EUR/USD','EUR/CHF'):
        for w in('0-150','0-600'):
            for m in('round trip, 2 units','round trip, 20 units'):
                for f in('1.2','2.5','5.0','7.5','10.0','14.4'):
                    c=[D.get((pair,f,w,m+x,ag)) for D in(P,I) for x in('',', filled')]
                    if not c[0]: continue
                    s=[side(r) for r in c]; k=[t for t in s if t!='-']
                    v=('CLAIM '+s[0] if len(set(k))==1 and s[0]!='open' else 'none') if len(k)==4 else 'waits ('+('/'.join(s[:2]))+')'
                    print(f'{pair} {w:6s}{m[12:]:9s}{f:>5s}% ',' | '.join(f'{sh(r):18s}' for r in c),' ',v)
