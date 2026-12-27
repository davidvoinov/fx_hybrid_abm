"""Medians by setting and design from the rows of runs/design_runs.py.

    python replication/tables/design/analyse.py runs_usd.jsonl OUT.csv [150, 600 or 1800] > OUT.txt

The name of the run file holds usd or chf. Medians over seeds with 95% bootstrap intervals, paired by seed with the
market without a facility at the same shock (settings of the market use their own control).
peak          largest best round trip of 2 units on one venue, bps
cost          what customers paid against the book mid, bps of notional
cost_fair     the same fills against the latent fair price
benefit       cost saved on common notional within size buckets, bps;
              benefit0 counts negative costs as zero
loss          what the facility gave up net of fees, quote units
loss_per_bp   median loss over median benefit
ratio         (empty when a median loss or benefit is not positive, without an interval
              when that happens in over 5% of the draws) loss per bp of the pool over that of the quoter / the ladder, both
              from the baseline of the same shock (matched runs use their own)

Customer benefit is read in several ways:
rt2, rt20  1. half the fall in the best one venue round trip at 2 and at 20 units,
           over the periods in which both arms quote
rt2_filled, rt20_filled  1b. the same with a period without a quote charged the highest
           round trip quoted in that seed by either arm
latent     2. fills against the latent price, matched by size, side and 30 seconds
own        3. fills against the book mid of each arm, matched by size
timed      4. half the fall in the round trip at the times and sizes customers traded
and, as extra checks, floor (own, negative costs as zero) and latent_size (latent
price, matched by size alone). refused is customer volume without a fill, in per
cent of the volume sent (common2 and common20 are the shares of periods, in per cent,
in which both arms quote 2 and 20 units), and no_assets the part refused because a customer sold
what it did not hold. The tape X_tape.jsonl has to stand beside X.jsonl.
"""

import csv, gzip, json, os, sys, collections, numpy as np
src, out = sys.argv[1:3]; W = sys.argv[3] if len(sys.argv) > 3 else '150'
op = gzip.open if src.endswith('.gz') else open
R = collections.defaultdict(dict); errors = 0; sigs = set()
for l in op(src, 'rt'):
    r = json.loads(l)
    if 'error' in r: errors += 1; continue
    sigs.add(r['sig'])
    if W in r['windows']: R[r['cfg']][(r['arm'], r['seed'])] = r
assert len(sigs) == 1, sigs
MEASURES = ('rt2', 'rt20', 'rt2_filled', 'rt20_filled', 'latent', 'timed', 'floor', 'latent_size')
# The threshold grid at the calibrated threshold is the base case, so it fills base seeds that are missing.
SAME = 'thr4.15@' if 'chf' in os.path.basename(src) else 'thr0.7@'
for cfg in [c for c in R if c.startswith(SAME)]:
    for k, r in R[cfg].items(): R['base@' + cfg.split('@')[1]].setdefault(k, r)
tape = src.replace('.jsonl', '_tape.jsonl')
A = lambda v: np.array([np.nan if x is None else x for x in v[:int(W)]], float)
def cells(trades, n):
    c = {}
    for t, side, q, px, mid, fair, pool in trades:
        if t >= n or fair is None: continue
        x = c.setdefault((0 if q <= 5 else 1 if q <= 20 else 2, side, t // 30), [0., 0.])
        x[0] += q * fair; x[1] += q * side * (px - fair) * 1e4
    return c
def rt(on, off):
    if on is None or off is None: return np.nan
    m = np.isfinite(on) & np.isfinite(off)
    return float(np.mean(off[m] - on[m])) / 2 if m.any() else np.nan
def both(on, off):
    return 100 * float(np.mean(np.isfinite(on) & np.isfinite(off))) if on is not None and off is not None else np.nan
def rt_filled(on, off):
    if on is None or off is None: return np.nan
    v = np.r_[on, off]
    if not np.isfinite(v).any(): return np.nan
    top = np.nanmax(v); full = lambda x: np.where(np.isfinite(x), x, top)
    return float(np.mean(full(off) - full(on))) / 2
def timed(on, off):
    if 'q2' not in on or 'q2' not in off: return np.nan
    n = b = 0.
    for t, _, q, _, _, fair, _ in off['trades']:
        k = 'q2' if q <= 5 else 'q20'
        if t >= int(W) or not np.isfinite(on[k][t] - off[k][t]): continue
        n += q * fair; b += q * fair * (off[k][t] - on[k][t]) / 2
    return b / n if n else np.nan
if os.path.exists(tape):
    for l in op(tape, 'rt'):
        r = json.loads(l); row = R[r['cfg']].get((r['arm'], r['seed']))
        if row is None or r['sig'] not in sigs or 'q2' in row['windows'][W]: continue
        w = row['windows'][W]; w['st'] = cells(r['trades'], int(W)); w['q2'], w['q20'] = A(r['q2']), A(r['q20'])
        if r['arm'] == 'none': w['trades'] = r['trades']
def matched_saving(a, z):
    if not a or not z: return np.nan
    n = b = 0.
    for k in a:
        if k in z and a[k][0] > 0 and z[k][0] > 0:   # fills that round to nothing carry no price
            m = min(a[k][0], z[k][0]); n += m; b += m * (z[k][1] / z[k][0] - a[k][1] / a[k][0])
    return b / n if n else np.nan
print('errors', errors, 'signature', sigs)
rng = np.random.default_rng(0)
POOLS = ('reserve', 'reserve_frozen')

def cost(b, floor=False):
    n = sum(x['notional'] for x in b.values()); c = sum(x['cost'] for x in b.values())
    return c / n * 1e4 if n else np.nan
def benefit(on, off, floor):
    n = b = 0.
    for k, o in on.items():
        f = off.get(k)
        if not f or o['notional'] <= 0 or f['notional'] <= 0: continue
        c = min(o['notional'], f['notional']); a, z = o['cost'] / o['notional'], f['cost'] / f['notional']
        if floor: a, z = max(a, 0), max(z, 0)
        n += c; b += c * (z - a)
    return b / n * 1e4 if n else np.nan
def get(w, *k):
    for x in k:
        w = w.get(x) if isinstance(w, dict) else None
        if w is None: return np.nan
    return w

# who traded against an order book arm: the block sale that opens the shock, directional customers,
# the other customers, fast providers, dealers, and orders the arm itself sent into standing quotes
GROUPS = ('block', 'directional', 'customers', 'fast', 'dealers', 'own')
def WHO(k):
    kind, cls = k.split('|')
    return 'own' if kind == 'hit' else {'Trader': 'block', 'Fundamentalist': 'directional', 'Random': 'customers',
                                        'FastRecyclerLP': 'fast', 'MarketMaker': 'dealers'}[cls]
def control(cfg, seed):
    d = R[cfg]
    if ('none', seed) in d: return d[('none', seed)]
    return R['base@' + cfg.split('@')[1].split('#')[0]].get(('none', seed))

def table(cfg, arm):
    rows = {}
    for (a, s), r in R[cfg].items():
        z = control(cfg, s)
        if a != arm or z is None: continue
        w, v = r['windows'][W], z['windows'][W]
        L = -get(w, 'provider_result'); cap = get(w, 'provider_capital') + (r.get('wallets') or 0)
        rows[s] = dict(peak=get(w, 'peak'), peak_change=get(w, 'peak') - get(v, 'peak'),
            unavailable=100 * get(w, 'unavailable_share'), quoted=get(w, 'quoted_cost'),
            excess_change=get(w, 'excess') - get(v, 'excess'),
            cost=cost(w['buckets']), cost_fair=cost(w['fair_buckets']),
            benefit=benefit(w['buckets'], v['buckets'], 0), benefit_floor=benefit(w['buckets'], v['buckets'], 1),
            benefit_latent_size=benefit(w['fair_buckets'], v['fair_buckets'], 0),
            benefit_rt2=rt(w.get('q2'), v.get('q2')), benefit_rt20=rt(w.get('q20'), v.get('q20')),
            benefit_rt2_filled=rt_filled(w.get('q2'), v.get('q2')), benefit_rt20_filled=rt_filled(w.get('q20'), v.get('q20')),
            common2=both(w.get('q2'), v.get('q2')), common20=both(w.get('q20'), v.get('q20')),
            benefit_latent=matched_saving(w.get('st'), v.get('st')), benefit_timed=timed(w, v) if 'trades' in v else np.nan,
            no_assets=100 * (w.get('refused_by_reason') or {}).get('no_assets', 0.) / (get(w, 'customer_routed') or np.nan),
            refused=100 * get(w, 'customer_refused') / get(w, 'customer_routed'), rt20=get(w, 'rt20'), rt20_missing=100 * get(w, 'rt20_missing'),
            customer_notional=get(w, 'customer_notional'),
            loss=L, loss_bp_of_capital=1e4 * L / cap if cap else np.nan,
            loss_customer=get(w, 'loss', 'customer'), loss_arbitrage=get(w, 'loss', 'arbitrage'),
            fee_customer=get(w, 'fees', 'customer'), fee_arbitrage=get(w, 'fees', 'arbitrage'),
            reserve_trading=get(w, 'reserve_change', 'trading'), reserve_arbitrage=get(w, 'reserve_change', 'arbitrage'),
            reserve_withdrawals=get(w, 'reserve_change', 'withdrawals'), reserve_repricing=get(w, 'reserve_change', 'repricing'),
            withdrawn_pct=-100 * get(w, 'reserve_change', 'withdrawals') / get(w, 'provider_capital'),
            exits=get(w, 'exits'), pool_capital=get(w, 'provider_capital'),
            displayed=r.get('displayed_base_at_opening') or np.nan, dealer_withdrawal=get(w, 'dealer_withdrawal'),
            volume_customer=get(w, 'volume_customer'), volume_arbitrage=get(w, 'volume_arbitrage'),
            gap=get(w, 'gap_mean'), dealers_ever_out=100 * get(w, 'dealers_ever_out'), dealers_out_mean=100 * get(w, 'dealers_out_mean'),
            dealers_out_peak=100 * get(w, 'dealers_out_peak'), stock_loss=get(w, 'stock_loss'), loss_with_stock=L + get(w, 'stock_loss'),
            **{'taken_' + g: sum(e[1] for k, e in (w.get('taken_by') or {}).items() if WHO(k) == g) if w.get('taken_by') else np.nan for g in GROUPS})
    return rows

def boot(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if x.size < 5: return (float(np.median(x)) if x.size else np.nan, np.nan, np.nan)
    b = np.median(rng.choice(x, (4000, x.size)), axis=1)
    return (float(np.median(x)), *np.quantile(b, [.025, .975]))
def ratio(p, q, key, L='loss'):
    """Loss per bp of p over that of q, seeds resampled together."""
    s = [k for k in p if k in q and all(np.isfinite([p[k][L], q[k][L], p[k][key], q[k][key]]))]
    if len(s) < 5: return (np.nan,) * 3
    A = {n: np.array([[d[k][L], d[k][key]] for k in s]) for n, d in (('p', p), ('q', q))}
    def f(i):
        m = {n: np.median(a[i], axis=-2) for n, a in A.items()}
        with np.errstate(all='ignore'):
            v = (m['p'][..., 0] / m['p'][..., 1]) / (m['q'][..., 0] / m['q'][..., 1])
        return np.where((m['p'] > 0).all(-1) & (m['q'] > 0).all(-1), v, np.nan)
    b = f(rng.integers(0, len(s), (4000, len(s)))); b = b[np.isfinite(b)]; x = float(f(np.arange(len(s))))
    # no interval when a median benefit or loss is not positive in more than 5% of the draws
    return (x, *np.quantile(b, [.025, .975])) if b.size >= 3800 else (x, np.nan, np.nan)

T, recs = {}, []
for cfg in list(R):
    for arm in sorted({a for a, _ in R[cfg]}): T[cfg, arm] = table(cfg, arm)
def benchmark(cfg, arm):
    """The other side of the comparison this setting belongs to."""
    shock = '@' + cfg.split('@')[1].split('#')[0]; stem = cfg.split('#')[0]
    pick = lambda a: next((T[c, a] for c in (cfg, stem + '#' + a, 'base' + shock) if (c, a) in T), {})
    return pick
for (cfg, arm), t in T.items():
    if not t: continue
    rec = dict(setting=cfg, arm=arm, seeds=len(t), measurable=sum(np.isfinite(r['loss']) for r in t.values()))
    for k in next(iter(t.values())):
        m, lo, hi = boot([r[k] for r in t.values()])
        rec[k], rec[k + '_lo'], rec[k + '_hi'] = m, lo, hi
    for k in ('benefit',) + tuple('benefit_' + m for m in MEASURES):
        rec['loss_per_bp' + k[7:]] = rec['loss'] / rec[k] if rec[k] > 0 else np.nan
    pick = benchmark(cfg, arm)
    for b, tag in (('dealer_of_last_resort', 'quoter'), ('passive_book', 'ladder')):
        for k in ('benefit',) + tuple('benefit_' + m for m in MEASURES):
            p, q = (t, pick(b)) if arm in POOLS else (pick('reserve'), t) if arm == b else ({}, {})
            rec[f'ratio_{tag}{k[7:]}'], rec[f'ratio_{tag}{k[7:]}_lo'], rec[f'ratio_{tag}{k[7:]}_hi'] = ratio(p, q, k) if p and q else (np.nan,) * 3
        for k in ('rt2', 'rt20'):   # with the fall in value of the stock of base counted on both sides
            c = f'ratio_{tag}_{k}_stock'
            rec[c], rec[c + '_lo'], rec[c + '_hi'] = ratio(p, q, 'benefit_' + k, 'loss_with_stock') if p and q else (np.nan,) * 3
        for k in ('loss', 'benefit_rt2', 'benefit_rt20'):   # pool less the other design, seed by seed
            c = f'diff_{tag}_{k}'
            rec[c], rec[c + '_lo'], rec[c + '_hi'] = boot([p[i][k] - q[i][k] for i in p if i in q]) if p and q else (np.nan,) * 3
    recs.append(rec)
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, list(recs[0])); w.writeheader()
    for r in recs: w.writerow({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in r.items()})
N = dict(none='none', reserve='pool', reserve_frozen='pool fixed', dealer_of_last_resort='quoter', passive_book='ladder')
f = lambda r, k, d=2: '-' if not np.isfinite(r[k]) else f"{r[k]:.{d}f} [{r[k+'_lo']:.{d}f}, {r[k+'_hi']:.{d}f}]"
for shock in ('@1.2', '@5.0', '@14.4'):
    print(f'\n=== shock {shock[1:]}%, window {W} s. Benefit, bps, then loss per bp of the pool over the quoter and over the ladder')
    for r in recs:
        if '@' + r['setting'].split('@')[1].split('#')[0] != shock: continue
        print(f"\n{r['setting'].replace(shock, '')} / {N[r['arm']]}  seeds {r['measurable']}/{r['seeds']}  peak {f(r, 'peak', 1)}  loss {f(r, 'loss', 0)}  refused {f(r, 'refused', 0)}, no assets {f(r, 'no_assets', 0)}, no 20 unit quote {f(r, 'rt20_missing', 1)}")
        if r['arm'] == 'none': continue
        for m in ('',) + tuple('_' + m for m in MEASURES):
            if np.isfinite(r['benefit' + m]):
                print(f"   {m[1:] or 'own':12s} benefit {f(r, 'benefit' + m):26s} quoter {f(r, 'ratio_quoter' + m):26s} ladder {f(r, 'ratio_ladder' + m)}")
