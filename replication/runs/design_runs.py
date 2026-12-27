"""Variations of the designs and of the market, one line for each simulation.

    python replication/runs/design_runs.py OUT.jsonl [group ...] --seeds 42 100 --workers 4

The currency pair is the one of the checked out branch. Groups:
    base, mid    the calibrated market over 150, 600 and 1,800 seconds, after falls of 1.2, 5 and 14.4 and of 7.5 and 10 per cent
    display      displayed size and levels of the order book arms
    match        other rules that match the resources
    arbitrage    limits on arbitrage
    reference    late, noisy or biased reference price
    providers    rules of the liquidity providers
    market       dealers, shock persistence, contagion and routing parameters
    fees         fee rules of the pool
    grid         dealer thresholds against the size of the fall
    route        routing rules
    calm         no shock
    price        quoted price of the order book arms
A finished (setting, arm, seed) is skipped only when the model signature is the same, so after a change of the
model the same command reruns everything. The parameters of the group match are read off the pilot seeds 90042 to
90061 and stored in OUT.matched.json with the signature. Customer fills and the paths of the round trip go to
OUT_tape.jsonl. The names of the settings carry the size of the fall, for example ref_delay30@14.4.
"""
import argparse, json, math, os, sys, time
from pathlib import Path
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from multiprocessing import Pool
import numpy as np
import tools.robustness.design_variations as D
from tools.robustness.signatures import model_signature
from tools.robustness.welfare_accounting import execution_window, _absolute_size_bucket

CHF = D.PRESET.startswith('snb')   # the pair of the branch
POOL, QUOTER, LADDER = 'reserve', 'dealer_of_last_resort', 'passive_book'
MAIN4 = ('none', POOL, QUOTER, LADDER)
SHORT, LONG = (150,), (150, 600, 1800)
SHOCKS = (1.2, 5.0, 14.4)
C = {}   # name -> (group, arms, windows, overrides)
MATCH = {}   # name -> (rule, arm, band, shock)

def add(group, name, arms, windows=SHORT, shock=1.2, **ov):
    C[f'{name}@{shock}'] = (group, arms, windows,
                            {**ov, 'fundamental_shock_pct': -shock})

for s in SHOCKS:
    add('base', 'base', MAIN4 + ('reserve_frozen',), LONG, s)
for s in (7.5, 10.0):   # between the medium and the severe shock, longer windows
    add('mid', 'base', MAIN4 + ('reserve_frozen',), LONG, s)
# Order book arms that show more of their capital, and wider steps
for s in (1.2, 14.4):
    for share in (0.1, 0.5, 1.0):
        for step in (1, 5, 10, 25):
            add('display', f'ladder_share{share}_step{step}', (LADDER,), SHORT, s,
                arm_display_share=share, arm_level_step_ticks=step)
        add('display', f'quoter_share{share}', (QUOTER,), SHORT, s, arm_display_share=share)
    for step in (5, 10, 25):
        add('display', f'ladder_asnow_step{step}', (LADDER,), SHORT, s, arm_level_step_ticks=step)
# Matching rules, filled in by matched()
for s in (1.2, 14.4):
    for arm in (QUOTER, LADDER):
        tag = 'quoter' if arm == QUOTER else 'ladder'
        for rule, band in (('pool_capital', None), ('displayed_depth', None),
                           ('displayed_depth', 3.0), ('displayed_depth', 10.0),
                           ('expected_loss', None)):
            MATCH[f'{rule}{"" if band is None else f"_band{band:g}"}_{tag}@{s}'] = (rule, arm, band, s)
# Arbitrage
for s in SHOCKS:
    add('arbitrage', 'arb_off', (POOL,), SHORT, s, amm_arbitrage='off')
    add('arbitrage', 'arb_off_repeg', (POOL,), SHORT, s, amm_arbitrage='off', amm_oracle_repeg=True)
    for share in (0.1, 0.5):
        add('arbitrage', f'arb_limited{share}', (POOL,), SHORT, s, amm_arbitrage='limited', amm_arbitrage_share=share)
    add('arbitrage', 'arb_free', (POOL,), SHORT, s, amm_arbitrage='free')
# Reference price
for s in SHOCKS:
    for d in (5, 30, 120):
        add('reference', f'ref_delay{d}', (POOL,), SHORT, s, arb_ref_delay=d)
    for n in (1, 5, 20):
        add('reference', f'ref_noise{n}', (POOL,), SHORT, s, arb_ref_noise_bps=float(n))
    for b in (-50, -10, 10, 50):
        add('reference', f'ref_bias{b:+d}', (POOL,), SHORT, s, arb_ref_bias_bps=float(b))
    add('reference', 'ref_all', (POOL,), SHORT, s, arb_ref_delay=30, arb_ref_noise_bps=5.0, arb_ref_bias_bps=10.0)
# Dealer thresholds at half and twice the calibrated value. On EUR/CHF the core
# dealer moves with the ladder, which starts above the EUR/USD core.
DEALERS = {
    'dealer_thr_half': dict(mm_withdraw_threshold=2.075, mm_core_threshold=4.875),
    'dealer_thr_double': dict(mm_withdraw_threshold=8.3, mm_core_threshold=11.1),
    'dealer_core_near': dict(mm_core_threshold=5.45),
    'dealer_core_far': dict(mm_core_threshold=10.45)} if CHF else {
    'dealer_thr_0.35': dict(mm_withdraw_threshold=0.35),
    'dealer_thr_1.4': dict(mm_withdraw_threshold=1.4),
    'dealer_core_2.0': dict(mm_core_threshold=2.0),
    'dealer_core_7.0': dict(mm_core_threshold=7.0)}
# Provider rules over long windows, then market assumptions on all arms
for s in (1.2, 14.4):
    for name, ov in {
            'patience_200': dict(amm_lp_exit_patience=200),
            'patience_100': dict(amm_lp_exit_patience=100),
            'adjust_x5': dict(amm_lp_max_adj=5 * 0.0023873085271651773),
            'adjust_x20': dict(amm_lp_max_adj=20 * 0.0023873085271651773),
            'losslimit_20bp': dict(amm_lp_exit_loss_limit=0.0020),
            'losslimit_5bp': dict(amm_lp_exit_loss_limit=0.0005),
            'loose_all': dict(amm_lp_exit_patience=200, amm_lp_redemption_cap=1.0,
                              amm_lp_max_adj=20 * 0.0023873085271651773,
                              amm_lp_exit_loss_limit=0.0020),
            'option_x10': dict(amm_lp_outside_option=1.3319e-08),
            # EUR/CHF has no cost of capital at the floor, so it also gets the EUR/USD rate
            **({'option_eurusd': dict(amm_lp_outside_option=1.3319e-09)} if CHF else {})}.items():
        add('providers', name, (POOL,), LONG, s, **ov)
for s in (1.2, 14.4):
    for name, ov in {
            **DEALERS,
            'persist_0.99': dict(liquidity_shock_decay=0.99, stress_overlay_decay=0.99, toxic_flow_decay=0.99),
            'persist_0.999': dict(liquidity_shock_decay=0.999, stress_overlay_decay=0.999, toxic_flow_decay=0.999),
            'contagion_0': dict(dealer_cascade_gain=0.0),
            'contagion_8': dict(dealer_cascade_gain=8.0),
            'routing_scale_4': dict(routing_cost_scale_bps=4.0),
            'routing_cap_0.05': dict(routing_prior_mix_cap=0.05),
            'routing_cap_0.5': dict(routing_prior_mix_cap=0.5)}.items():
        add('market', name, MAIN4, SHORT, s, **ov)
# Fees, base fee 1 bp
for s in SHOCKS:
    for f in (5, 20):
        add('fees', f'flat_{f}bp', (POOL,), SHORT, s, hfmm_fee=f / 1e4)
    for rule in ('linear', 'quadratic', 'threshold'):
        for cap in (5, 20):
            extra = dict(fee_threshold_multiple=float(cap)) if rule == 'threshold' else {}
            add('fees', f'{rule}_cap{cap}', (POOL,), SHORT, s, dynamic_fee=True,
                fee_rule=rule, fee_cap_multiple=float(cap), **extra)

# Dealer thresholds against the size of the fall, the same grid on both pairs. The core
# dealer stays 2.8 above the first rung, as in both calibrated models.
for th in (0.35, 0.7, 1.4, 2.8, 4.15):
    for s in (1.2, 2.5, 5.0, 10.0, 14.4):
        add('grid', f'thr{th}', MAIN4, (150, 600), s, mm_withdraw_threshold=th, mm_core_threshold=round(th + 2.8, 2))
# Routing. The placebo sends a fixed share of the customer flow to the pool whatever it costs,
# 'cheapest' sends each trade to the venue with the lower cost, 'noise0' removes the noise in
# the perceived cost, 'slow' weakens the return of the latent price to its anchor.
ROUTES = {'fixed22': dict(venue_choice_rule='fixed_share', amm_share_pct=22.0),
          'fixed50': dict(venue_choice_rule='fixed_share', amm_share_pct=50.0),
          'cheapest': dict(deterministic=True), 'noise0': dict(cost_noise_std=0.0),
          'slow': dict(_reversion=0.002), 'cheapest_slow': dict(deterministic=True, _reversion=0.002)}
for s in (1.2, 5.0, 14.4):
    for name, ov in ROUTES.items():
        add('route', f'route_{name}', (MAIN4 if name == 'slow' else (POOL,)), (150, 600), s, **ov)
# No shock at all, the same windows
add('calm', 'base', MAIN4, LONG, 0.0, _calm=1)
for name, ov in ROUTES.items():
    add('calm', f'route_{name}', (POOL,), LONG, 0.0, _calm=1, **ov)
# Price of the order book arms, as a multiple of the matched round trip price of the pair
# (2.3212 bp on EUR/USD, 2.3019 on EUR/CHF). Everything else in the two arms stays.
for s in (1.2, 14.4):
    for m in (0.5, 0.75, 1.5, 2, 4, 8):
        add('price', f'arm_price_x{m:g}', (QUOTER, LADDER), (150, 600), s, arm_spread_bps=m * D.ARM_SPREAD_BPS)
_args, _auto = D._arguments, D._auto_stress_around_shock
_special = {}
def _arguments(arm, seed, overrides):
    """Keys that start with an underscore are settings of this script."""
    o = dict(overrides or {}); _special.clear()
    for k in [k for k in o if k.startswith('_')]: _special[k] = o.pop(k)
    return _args(arm, seed, o)
def _auto_stress(args):
    if _special.get('_calm'): args.shock_iter = 50000   # the windows still open at the usual period
    _auto(args)
D._arguments, D._auto_stress_around_shock = _arguments, _auto_stress

# Who trades against the ladder and the quoter, fill by fill
from AgentBasedModel.utils.orders import OrderList
_fulfill = OrderList.fulfill
def _kind(order):
    a = order.trader or getattr(order, 'settlement_account', None)
    return 'none' if a is None else f"{getattr(a, 'type', '?')}|{type(a).__name__}"
def fulfill(self, order, t_cost):
    n, side = len(order.fills), 1 if order.order_type == 'bid' else -1
    r = _fulfill(self, order, t_cost); ids = _seen.get('ids', ())
    if ids:
        own = getattr(order.trader, 'id', None) in ids
        for x in r.fills[n:]:
            if x['maker_id'] in ids and not own: _seen['fills'].append((_kind(order), side, x['quantity'], x['price']))
            elif own: _seen['fills'].append(('hit|' + str(x['maker_type']), -side, x['quantity'], x['price']))
    return r
OrderList.fulfill = fulfill

_build = D.build_sim
_seen = {}

def _hooked(args):
    """Wallets of the providers and the gap of the book mid, period by period."""
    sim = _build(args); step = sim.simulate; shock = 350 if _special.get('_calm') else int(args.shock_iter)
    arms = [t for t in sim.traders if getattr(t, 'is_facility_arm', False)]
    dealers = [t for t in sim.traders if type(t).__name__ == 'MarketMaker' and not getattr(t, 'is_facility_arm', False)]
    if '_reversion' in _special:
        env = next(t.env for t in sim.traders if getattr(t, 'env', None) is not None)
        assert env._price_reversion == 0.12; env._price_reversion = _special['_reversion']
    _seen.clear(); _seen.update(gap=[], q2=[], q20=[], fills=[], taken=[], base=[], out=[], ids={t.id for t in arms}); pos = [0]
    lps = [lp for pop in getattr(sim, 'lp_providers', []) or [] for lp in getattr(pop, 'providers', [])]
    def simulate(n, silent=True):
        for _ in range(n):
            _seen['fills'].clear(); step(1, silent=silent); pos[0] += 1
            p = float(sim.logger.fair_price_series[-1]); d = {}
            for k, side, q, px in _seen['fills']:   # [quantity, gain of the other side at the latent price]
                e = d.setdefault(k, [0., 0.]); e[0] += q; e[1] += side * (p - px) * q
            _seen['taken'].append(d)
            _seen['base'].append(sum(float(t.assets) for t in arms) + sum(float(v.x) for v in sim.amm_pools.values())
                                 + sum(float(l.wallet_base) for l in lps))
            _seen['out'].append([t.mm_state == 'withdrawn' for t in dealers])
            if pos[0] == shock:
                _seen['wallets'] = sum(float(l.wallet_base) * p + float(l.wallet_cash) for l in lps)
            if pos[0] > shock:
                try: g = 1e4 * (float(sim.clob.mid_price()) - p) / p
                except Exception: g = float('nan')
                _seen['gap'].append(g)
                for size in (2, 20):
                    c = D.round_trip_bps(sim.clob, sim.amm_pools.values(), float(size), p)
                    _seen[f'q{size}'].append((c['best'], c['book']))
    sim.simulate = simulate
    return sim
D.build_sim = _hooked

def job(task):
    name, arm, seed, windows, ov, sig = task
    try:
        row, sim, shock = D.simulate(arm, seed, windows, ov, return_sim=True)
        price = list(sim.logger.fair_price_series)
        for n in windows:
            w = row['windows'][str(n)]
            w['buckets'] = execution_window(sim, shock, (0, n))[2]
            fair = {}   # the same fills against the fair price
            for tr in sim.logger.trade_log:
                if str(tr.get('execution_source', 'routed_customer')) != 'routed_customer': continue
                t = int(tr['t'])
                if not shock <= t < shock + n: continue
                q, x, p0 = float(tr['quantity']), float(tr['all_in_exec_price']), float(price[t])
                b = fair.setdefault(_absolute_size_bucket(q), {'notional': 0., 'cost': 0.})
                b['notional'] += q * p0
                b['cost'] += (1 if str(tr['side']).lower() == 'buy' else -1) * (x - p0) * q
            w['fair_buckets'] = fair
            for size in (2, 20):   # executable round trip on one venue
                q = np.asarray(_seen[f'q{size}'][:n], float)
                for i, tag in ((0, ''), (1, '_book')):
                    x = q[:, i][np.isfinite(q[:, i])]
                    w[f'rt{size}{tag}'] = float(x.mean()) if x.size else None
                    w[f'rt{size}{tag}_missing'] = 1 - x.size / n
            why = {}
            for reasons in sim.logger.refusal_reason_volume.values():
                for k, v in reasons.items():
                    x = float(sum(v[shock:shock + n]))
                    if x: why[k] = why.get(k, 0.) + x
            w['refused_by_reason'] = why
            taken = {}
            for d in _seen['taken'][shock:shock + n]:
                for k, (q, x) in d.items():
                    e = taken.setdefault(k, [0., 0.]); e[0] += q; e[1] += x
            w['taken_by'] = taken
            if arm != 'none':   # change in value of the stock of base held, whatever was traded
                b, p = np.asarray(_seen['base'], float), np.asarray(price, float)
                w['base_opening'] = float(b[shock - 1]); t = np.arange(shock, shock + n)
                w['stock_loss'] = float(-(b[t - 1] * (p[t] - p[t - 1])).sum())
            out = np.asarray(_seen['out'][shock:shock + n], float)
            w['dealers_ever_out'] = float(out.max(axis=0).mean()); w['dealers_out_mean'] = float(out.mean()); w['dealers_out_peak'] = float(out.mean(axis=1).max())
            for kind in ('routed', 'refused'):
                w[f'customer_{kind}'] = float(sum(sum(v[shock:shock + n]) for v in getattr(sim.logger, kind + '_volume').values()))
            g = np.asarray(_seen['gap'][:n], float)
            w['gap_mean'] = float(np.nanmean(g)) if np.isfinite(g).any() else None
            for v, _ in [(1, 1)] if sim.amm_pools else []:
                pool = next(iter(sim.amm_pools.values()))
                for src, h in pool.source_history.items():
                    w[f'volume_{src}'] = float(np.abs(np.asarray(h['dx'][shock:shock + n], float)).sum())
        row['wallets'] = _seen.get('wallets')
        # Tape: every customer fill of the longest window [period after the shock,
        # side, quantity, price, book mid, fair price, 1 if on the pool], then paths of
        # the best round trip at 2 and 20 units and of the gap over the longest window.
        R = lambda x, k: round(float(x), k) if x is not None and math.isfinite(float(x)) else None
        row['tape'] = dict(
            trades=[[int(tr['t']) - shock, 1 if str(tr['side']).lower() == 'buy' else -1, R(tr['quantity'], 4),
                     R(tr['all_in_exec_price'], 6), R(tr.get('common_reference_price', float('nan')), 6),
                     R(price[int(tr['t'])], 6), int(tr['venue'] != 'clob')]
                    for tr in sim.logger.trade_log
                    if str(tr.get('execution_source', 'routed_customer')) == 'routed_customer'
                    and shock <= int(tr['t']) < shock + windows[-1]],
            q2=[R(x[0], 3) for x in _seen['q2'][:windows[-1]]], q20=[R(x[0], 3) for x in _seen['q20'][:windows[-1]]],
            gap=[R(x, 2) for x in _seen['gap'][:windows[-1]]])
        # deterministic JSON: no NaN
        row = json.loads(json.dumps(row), parse_constant=lambda c: None)
    except Exception as e:
        row = {'arm': arm, 'seed': seed, 'error': repr(e)}
    return {'cfg': name, 'sig': sig, **row}

def matched(names, workers, sig, out):
    """Overrides of the group match, from the pilot seeds."""
    from tools.robustness.design_matching import matched_overrides
    path = out + '.matched.json'
    store = json.load(open(path)) if os.path.exists(path) else {}
    for name in names:
        if store.get(name, {}).get('sig') == sig: continue
        rule, arm, band, s = MATCH[name]
        try:
            m = matched_overrides(rule, arm=arm, cost_bps=band, workers=workers,
                                  overrides={'fundamental_shock_pct': -s})
            store[name] = {'sig': sig, 'overrides': m}
        except ValueError as e:
            store[name] = {'sig': sig, 'failed': str(e)}
        print(time.strftime('%H:%M:%S'), 'matched', name, store[name], flush=True)
        json.dump(store, open(path, 'w'), indent=1)
    return store

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output')
    parser.add_argument('groups', nargs='*', default=[], help='default: all of them')
    parser.add_argument('--seeds', nargs=2, type=int, default=(90042, 2), metavar=('FIRST', 'COUNT'))
    parser.add_argument('--workers', type=int, default=4)
    a = parser.parse_args(); OUT, (s0, n), w = os.path.abspath(a.output), a.seeds, a.workers
    known = ['base', 'mid', 'display', 'match', 'arbitrage', 'reference', 'providers', 'market', 'fees', 'grid', 'route', 'calm', 'price']
    groups = a.groups or known
    if set(groups) - set(known): parser.error('groups are ' + ', '.join(known))
    sig = model_signature(); done = set()
    for path in (OUT, OUT.replace('.jsonl', '') + '_tape.jsonl'):   # a stopped run can leave half a line
        if os.path.exists(path):
            data = open(path, 'rb').read(); keep = data.rfind(b'\n') + 1
            if keep < len(data): open(path, 'r+b').truncate(keep)
    if os.path.exists(OUT):
        for l in open(OUT):
            r = json.loads(l)
            if 'error' not in r and r['sig'] == sig: done.add((r['cfg'], r['arm'], r['seed']))
    for g in groups:
        todo = {k: v[1:] for k, v in C.items() if v[0] == g}
        if g == 'match':
            for name, m in matched(MATCH, w, sig, OUT).items():
                if 'failed' in m or name not in MATCH: continue
                _, arm, _, s = MATCH[name]
                for a in (POOL, arm):
                    if a in m['overrides']:   # an arm the rule leaves alone is in base
                        todo.setdefault(name, ((), SHORT, None))
                        o = {**m['overrides'][a], 'fundamental_shock_pct': -s}
                        todo[name + '#' + a] = ((a,), SHORT, o)
                todo.pop(name, None)
        tasks = [(k, a, s, win, ov, sig) for s in range(s0, s0 + n) for k, (arms, win, ov) in todo.items()
                 for a in arms if (k, a, s) not in done]
        t = time.time(); bad = 0
        with Pool(w, maxtasksperchild=50) as p, open(OUT, 'a') as f, open(OUT.replace('.jsonl', '') + '_tape.jsonl', 'a') as tape:
            for r in p.imap_unordered(job, tasks, chunksize=1):
                k = r.pop('tape', None)
                if k: tape.write(json.dumps({'cfg': r['cfg'], 'arm': r['arm'], 'seed': r['seed'], 'sig': r['sig'], **k}) + '\n'); tape.flush()
                bad += 'error' in r; f.write(json.dumps(r) + '\n'); f.flush()
        print(time.strftime('%H:%M:%S'), 'group', g, 'done', len(tasks), 'runs', bad, 'errors', round(time.time() - t), 's', flush=True)
