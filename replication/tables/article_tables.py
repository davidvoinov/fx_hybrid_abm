"""Rows of the tables on the final block, in LaTeX.

    python replication/tables/article_tables.py RESULTS

RESULTS holds facts.json, held.txt, tables_{usd,chf}.csv, impact_tables_{usd,chf}.csv, impactmid_tables_{usd,chf}.csv and
equal_{out,charged}_{plain,impact}_{usd,chf}_{150,600}.txt, as written by replication/tables.sh.
"""
import csv, json, os, re, sys
H=(sys.argv[1] if __name__=='__main__' else os.environ['RESULTS']).rstrip('/')+'/'
F=json.load(open(H+'facts.json')); FALL=['1.2','2.5','5.0','7.5','10.0','14.4']; PAIR={'usd':'EUR/USD','chf':'EUR/CHF'}
ARM={'P':'reserve','H':'reserve_frozen','Q':'dealer_of_last_resort','L':'passive_book','N':'none'}
NAME={'Q':'obliged quoter','L':'passive ladder'}; LONG={'N':'No facility','P':'Reserve priced pool','H':'Pool with capital held','Q':'Obliged quoter','L':'Passive ladder'}
def _rd(*fs): return {(r['pair'],r['fall'],r['window'],r['measure'],r['pool'],r['against'] or '-',r['design']):r for f in fs for r in csv.DictReader(open(H+f))}
T=_rd('tables_usd.csv','tables_chf.csv'); TI=_rd(*[f'{k}_{p}.csv' for p in PAIR for k in ('impact_tables','impactmid_tables')])
def row(p,c,w,m,a,imp=0,pool='pool'):
    D=TI if imp else T; k=(PAIR[p],c,'0-'+w,m,pool,NAME.get(a,a),NAME.get(a,a)); return D[k]
def ra(p,c,w,m,a,imp=0,pool='pool'):
    r=row(p,c,w,m,a,imp,pool); return None if r['ratio']=='no ratio' else tuple(float(r[k]) for k in('ratio','low95','high95'))
R2,R20,LP,OB='round trip, 2 units','round trip, 20 units','latent price','own book mid'
def side(t): return 'none' if t is None else 'P' if t[2]<1 else 'O' if t[1]>1 else '='
def claim(p,c,w,n,a):
    m=R2 if n==2 else R20; s={side(ra(p,c,w,m+f,a,i)) for f in('',', filled') for i in(0,1)}; return s.pop() if len(s)==1 and s<={'P','O'} else '='
def nclaim(w,a,p=None,n=None): 
    z=[claim(q,c,w,k,a) for q in PAIR if p in(None,q) for c in FALL for k in(2,20) if n in(None,k)]; return z.count('P'),z.count('O'),z.count('=')
def d(x,n=2): return ('%.'+str(n)+'f')%x
def num(x,n=0): return '{:,.{}f}'.format(x,n).replace(',','{,}')
def m(x,n=2): return '\\('+num(x,n)+'\\)'
def sg(x,n=2): return ('+' if x>0 else '-')+num(abs(x),n)
def ci(v,n=2,s=False):
    f=(lambda x:sg(x,n)) if s else (lambda x:num(x,n)); return '\\(['+f(v[1])+','+f(v[2])+']\\)'
def vc(v,n=2,s=False): return '\\('+(sg(v[0],n) if s else num(v[0],n))+'\\) '+ci(v,n,s)
def f(p,c,a,k): return F[p][c][ARM.get(a,a)][k]
def con(p,c,name,k): return F[p][c]['contrast'][name][k]
def R(p,c,w,n,a,filled=0,imp=0,pool='pool'): return ra(p,c,w,(R2 if n==2 else R20)+(', filled' if filled else ''),a,imp,pool)
def sav(p,c,a,n=2,w='150',filled=0):
    q=(R2 if n==2 else R20)+(', filled' if filled else '')
    for k,r in T.items():
        if k[0]==PAIR[p] and k[1]==c and k[2]=='0-'+w and k[3]==q and r['design']==({'P':'pool'}|NAME).get(a,a): return float(r['saving'])
HELD={}
for l in open(H+'held.txt'):
    q=re.match(r'(\w+) ([\d.]+) 0-(\d+) rt(\d+) held/ladder ([\d.]+) \[([\d.]+), ([\d.]+)\] saves ([-\d.]+) / full pool ([-\d.]+) / ladder ([-\d.]+) \|\| charged ([\d.]+) \[([\d.]+), ([\d.]+)\] saves ([-\d.]+) / full pool ([-\d.]+) / ladder ([-\d.]+)',l)
    g=[float(x) for x in q.groups()[4:]]; HELD[q[1],q[2],q[3],int(q[4])]=dict(out=tuple(g[:3]),ch=tuple(g[6:9]),s=dict(H=g[3],P=g[4],L=g[5]),sc=dict(H=g[9],P=g[10],L=g[11]))
# ---------- tables
def shocksize():
    o=''
    for p in PAIR:
        o+='\\multicolumn{11}{@{}l}{\\textit{'+PAIR[p]+' settings}} \\\\\n'
        for c in FALL:
            h=HELD[p,c,'150',2]['s'],HELD[p,c,'150',20]['s']
            o+=' & '.join([m(float(c),1),m(100*f(p,c,'N','withdrawal_med')[0],0)]+[m(f(p,c,a,'loss')[0],0) for a in 'PQL']+[m(h[0]['P']),m(sav(p,c,'Q')),m(h[0]['L'])]+[m(h[1]['P']),m(sav(p,c,'Q',20)),m(h[1]['L'])])+' \\\\\n'
        if p=='usd': o+='\\midrule\n'
    return o
def ranking():
    o=''
    for p in PAIR:
        o+='\\multicolumn{8}{@{}l}{\\textit{'+PAIR[p]+' settings}} \\\\\n'
        for a in 'LQ':
            for w in('150','600'):
                for n in(2,20):
                    e=[]
                    for c in FALL:
                        x,y=R(p,c,w,n,a),R(p,c,w,n,a,1); k=claim(p,c,w,n,a)
                        t='\\('+(num(x[0],2) if x else '\\text{none}')+'/'+(num(y[0],2) if y else '\\text{none}')+'\\)'
                        e.append(t+{'P':'$^{P}$','O':'$^{'+a+'}$','=':''}[k])
                    o+=(NAME[a].capitalize() if w=='150' and n==2 else '')+' & \\('+w+'\\), \\('+str(n)+'\\) & '+' & '.join(e)+' \\\\\n'
            if a=='L': o+='\\addlinespace[2pt]\n'
        if p=='usd': o+='\\midrule\n'
    return o
def cell(t,why=''): return why if t is None else '\\shortstack{\\('+num(t[0],2)+'\\)\\\\ \\(['+num(t[1],2)+','+num(t[2],2)+']\\)}'
def lat(p,c,a,i):
    r=row(p,c,'150',LP,a,i)
    return cell(ra(p,c,'150',LP,a,i),'none, pool' if r['ratio']=='no ratio' and float(r['low'])>0 else 'none, rival')
def latent():
    o=''
    for p in PAIR:
        for a in 'QL':
            for i in(0,1):
                q=[]
                for c in FALL:
                    r=row(p,c,'150',LP,a,i); t=ra(p,c,'150',LP,a,i)
                    q.append(cell(t,'no saving'+('$^{'+('p' if float(r['low'])>0 else 'o')+'}$')))
                o+=(PAIR[p]+', '+NAME[a].replace('obliged ','').replace('passive ','') if not i else '')+' & '+('No' if not i else 'Yes')+' & '+' & '.join(q)+' \\\\[5pt]\n'
        if p=='usd': o+='\\midrule\n'
    return o
def midmeasure(): return ''.join(PAIR[p]+' settings, '+NAME[a]+' & '+' & '.join(cell(ra(p,c,'150',OB,a),'none') for c in FALL)+' \\\\[5pt]\n' for p in PAIR for a in 'QL')
def full(a):
    o=''
    for p in PAIR:
        for w in('150','600'):
            for n in(2,20):
                for c in FALL:
                    e=[]
                    for i in(0,1):
                        for q in(0,1):
                            t=R(p,c,w,n,a,q,i); e.append('none' if t is None else '\\('+num(t[0],2)+'\\ ['+num(t[1],2)+','+num(t[2],2)+']\\)')
                    k={'P':'pool','O':NAME[a].split()[1],'=':'none'}[claim(p,c,w,n,a)]
                    o+=(PAIR[p] if n==2 and w=='150' and c=='1.2' else '')+' & '+('\\('+w+'\\)' if n==2 and c=='1.2' else '')+' & '+('\\('+str(n)+'\\)' if c=='1.2' else '')+' & \\('+num(float(c),1)+'\\) & '+' & '.join(e)+' & '+k+' \\\\\n'
                if (w,n)!=('600',20): o+='\\addlinespace[1pt]\n'
        if p=='usd': o+='\\midrule\n'
    return o
def state():
    o=''
    for p in PAIR:
        o+='\\multicolumn{13}{@{}l}{\\textit{'+PAIR[p]+' settings}} \\\\\n'
        for c in FALL:
            o+=' & '.join([m(float(c),1)]+[m(f(p,c,a,'gapabs')[0],0) for a in 'NPQL']+[m(100*f(p,c,a,'withdrawal_med')[0],0) for a in 'NPQL']+[m((100-f(p,c,a,'filled_rt20')+3*f(p,c,a,'late_empty_rt20'))/4,1) for a in 'NPQL'])+' \\\\\n'
        if p=='usd': o+='\\midrule\n'
    return o
def arms(): return ''.join(LONG[a]+' & '+' & '.join('$'+sg(f('usd','1.2',a,k)[0])+'$' for k in('d_peak','d_cost','d_mean'))+' \\\\\n' for a in 'PHQL')
def earnings():
    o=''
    for a in 'PHQL':
        c0,l=f('usd','1.2',a,'calm')[0],f('usd','1.2',a,'loss')[0]
        o+=LONG[a]+f' & $+{c0:.3f}$ & $-{num(l,1)}$ & $+{f("usd","1.2",a,"calm_pctK")[0]:.5f}$ & $-{l/9520.02:.4f}$ & '+('\\('+num(l/c0,0)+'\\)' if c0>1e-6 else 'none')+' \\\\\n'
    return o
def euro():
    o=''
    for a in 'PHQL':
        e=[]
        for p in PAIR:
            for c in('1.2','14.4'): e+=[m(f(p,c,a,'loss')[0]/100,1),m(f(p,c,a,'money')[0]/100,2),m(f(p,c,a,'loss_per_money')[0],0)]
        o+=LONG[a]+' & '+' & '.join(e)+' \\\\\n'
    return o
def large():
    o=''
    for n,a in(('No facility','none'),('Pool','reserve'),('Pool with capital held','reserve_frozen'),('Obliged quoter','dealer_of_last_resort'),('\\quad full display','dealer_full'),('Passive ladder','passive_book'),('\\quad quarter of the capital','passive_book_quarter'),('\\quad full display','passive_book_full')):
        e=[]
        for p in PAIR:
            for c in('1.2','14.4'):
                g=F[p][c][a]; z=g['cost1000']; e+=[m(g['filled300.0'],0),m(g['filled_rt1000'],0),m(z[0],1) if g['filled_rt1000']>50 and z[0]==z[0] else '']
        o+=n+' & '+' & '.join(e)+' \\\\\n'
    return o
if __name__=='__main__':
    for g in(shocksize,ranking,latent,midmeasure,state,arms,earnings,euro,large): print('\n#',g.__name__); print(g())
    print('\n# full, ladder\n'+full('L')+'\n# full, quoter\n'+full('Q'))
    print('# cases with the pool cheaper, dearer and open, against the ladder and the quoter, 150 and 600 seconds:',nclaim('150','L'),nclaim('600','L'),nclaim('150','Q'),nclaim('600','Q'))
