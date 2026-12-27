"""The final block. One simulated market for each seed, setting and design.

    python replication/runs/final_panel.py OUT.jsonl fall_1.2 fall_14.4 --seeds 40042 300 --workers 4

The currency pair is the one of the checked out branch. Every line of OUT.jsonl holds one market: the executable
round trip of 2, 20 and 1,000 units on one venue in every second, all customer trades, the account of the
provider and, for a pool, its loss by source. A stopped run continues where it ended.

Settings: fall_1.2, fall_2.5, fall_5.0, fall_7.5, fall_10.0 and fall_14.4 are the calibrated market of the branch.
usd_14.4 and usd_14.4+NAME belong to the branch eur_usd and give one group of settings its EUR/CHF value
(thr, thrcore, lp, liq, grid, match, opp, all). vol171_FALL belongs to eur_chf and lowers the volatility of the
latent price from 3.36 to 1.71 per cent a year.
"""
import argparse, json, math, os, sys
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
REPO = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from dataclasses import asdict
from multiprocessing import Pool
import numpy as np
import tools.robustness.welfare_accounting as W
from tools.robustness.design_variations import losses_by_source

ARMS = ('none reserve reserve_frozen dealer_of_last_resort passive_book passive_book_full passive_book_quarter reserve_eqloss '
        'reserve_175 reallocation_175 dealer_full pool_x0.125 pool_x0.25 pool_x0.5 ladder_d12 ladder_d25 ladder_d60').split()
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('output')
parser.add_argument('settings', nargs='+')
parser.add_argument('--seeds', nargs=2, type=int, default=(90042, 2), metavar=('FIRST', 'COUNT'))
parser.add_argument('--workers', type=int, default=4)
parser.add_argument('--arms', nargs='+', default=ARMS, choices=ARMS)
parser.add_argument('--impact', type=float, default=0, help='move of the latent price in bps for each base unit of net customer purchases')
parser.add_argument('--venues', action='store_true', help='also record the quotes of the dealers alone, of the facility alone, the gap of the pool and the round trip of 300 units')
OPT = parser.parse_args()          # read at import, so that worker processes see the same options
IMPACT, VENUES = OPT.impact, OPT.venues
from tools.robustness.facility_arms import OUTCOME_SIZE as SIZE
PRE, SHORT, LONG = 200, 150, 600          # recording starts, the main window, the longer window, in seconds
CALM, WINDOWS = (-200, -50), ((-200, -50), (0, SHORT), (SHORT, LONG))
SIZES = (100.0, 300.0, 600.0)             # sizes for which only the share of quoted seconds is kept
IS_CHF = W.PRESET.startswith('snb')
# opening reserves of the pool that give the expected loss of the ladder, set on the pilot seeds 90042 to 90061
EQLOSS = {1.2: 721511.0, 14.4: 596114.0} if IS_CHF else {1.2: 645842.0, 14.4: 682292.0}
# groups of settings in which EUR/CHF differs from EUR/USD
CHF = {
    'thr': dict(mm_withdraw_threshold=4.15),
    'thrcore': dict(mm_withdraw_threshold=4.15, mm_core_threshold=6.95),
    'lp': dict(n_fast_lp=1, fast_lp_base_withdraw_prob=0.65),
    'liq': dict(liquidity_shock_frac=0.65),
    'grid': dict(price_tick=0.0008326, price_vol_scale=0.0007201),
    'match': dict(arm_spread_bps=2.3019),
    'opp': dict(amm_lp_outside_option=0.0, FUNDING=0.0),
}
FALLS = (1.2, 2.5, 5.0, 7.5, 10.0, 14.4)
C = {f'fall_{s}': dict(fundamental_shock_pct=-s) for s in FALLS}
C['usd_14.4'] = dict(fundamental_shock_pct=-14.4)
C |= {f'usd_14.4+{k}': dict(v, fundamental_shock_pct=-14.4) for k, v in CHF.items()}
C['usd_14.4+all'] = {k: v for name in ('thrcore', 'lp', 'liq', 'grid', 'match', 'opp') for k, v in CHF[name].items()} | dict(fundamental_shock_pct=-14.4)
C |= {f'vol171_{s}': dict(fundamental_shock_pct=-s, price_vol_scale=0.0007201 * 1.71 / 3.36) for s in FALLS}
if set(OPT.settings) - set(C): parser.error('unknown settings: ' + ' '.join(sorted(set(OPT.settings) - set(C))))

_defaults, _build = W._apply_preset_defaults, W.build_sim
_state = {}

def _patched_defaults(parser, args):
    _defaults(parser, args)
    for k, v in _state['ov'].items():
        if k == 'FUNDING': continue
        assert hasattr(args, k), k
        setattr(args, k, v)

def _patched_build(args):
    sim = _build(args); shock = int(args.shock_iter); step = sim.simulate
    if 'FUNDING' in _state['ov']: sim.env._funding_rate_scale = _state['ov']['FUNDING']
    rec = _state['rec'] = []; pos = [0]; _state['big'] = []
    def quote():
        """The cost of 2 units with each side on its cheaper venue, the best round trip on one venue
        at 2, 20 and 1,000 units, and the gap between the mid of the book and the latent price in bps."""
        pool = list(sim.amm_pools.values())[0] if sim.amm_pools else None
        ref = float(sim.logger.fair_price_series[-1]); row = []
        # the book states costs over its own mid, so both venues are put over the latent price
        try: scale = float(sim.clob.mid_price()) / ref
        except Exception: scale = float('nan')
        for size in (SIZE, 20.0, 1000.0):
            try: b, s = (scale * float(sim.clob.cost_bps(size, x)) for x in ('buy', 'sell'))
            except Exception: b = s = float('nan')
            split, venue = b + s, b + s
            if pool is not None:
                pb = float(pool.quote_buy(size, ref)['cost_bps']); ps = float(pool.quote_sell(size, ref)['cost_bps'])
                if math.isfinite(pb) and math.isfinite(ps):
                    split = min(b, pb) + min(s, ps); venue = float(np.nanmin([b + s, pb + ps]))
            row += [split, venue] if size == SIZE else [venue]
        try: gap = 1e4 * (float(sim.clob.mid_price()) - ref) / ref
        except Exception: gap = float('nan')
        if pos[0] > shock and pos[0] <= shock + SHORT:
            ok = []
            for size in SIZES:
                try: book = all(math.isfinite(float(sim.clob.cost_bps(size, x))) for x in ('buy', 'sell'))
                except Exception: book = False
                ok.append(book or (pool is not None and math.isfinite(float(pool.quote_buy(size, ref)['cost_bps']))
                                   and math.isfinite(float(pool.quote_sell(size, ref)['cost_bps']))))
            _state['big'].append(ok)
        if not VENUES: return row + [gap]
        def own(keep):     # round trip of SIZE units on the orders that keep() selects, over the latent price
            v = {}
            for side in ('ask', 'bid'):
                left, paid = SIZE, 0.
                for o in sim.clob.exchange.order_book[side]:
                    if not keep(getattr(o.trader, 'is_facility_arm', False)): continue
                    q = min(left, float(o.qty)); left -= q; paid += q * float(o.price)
                    if left <= 1e-9: break
                if left > 1e-9: return float('nan')
                v[side] = paid / SIZE
            return 1e4 * (v['ask'] - v['bid']) / ref + 2 * (sim.clob.f_broker + sim.clob.f_venue)
        dealers = own(lambda x: not x); pgap = float('nan')
        if pool is None: fac = own(lambda x: x)
        else:
            fac = sum(float(q(SIZE, ref)['cost_bps']) for q in (pool.quote_buy, pool.quote_sell)); pgap = 1e4 * (float(pool.mid_price()) - ref) / ref
        try: b3 = scale * sum(float(sim.clob.cost_bps(300.0, x)) for x in ('buy', 'sell'))
        except Exception: b3 = float('nan')
        if pool is not None:
            p3 = sum(float(q(300.0, ref)['cost_bps']) for q in (pool.quote_buy, pool.quote_sell))
            if math.isfinite(p3): b3 = min(b3, p3) if math.isfinite(b3) else p3
        return row + [gap, dealers, fac, pgap, b3]
    env = next(x.env for x in sim.traders if getattr(x, 'env', None) is not None); seen = [0]
    def simulate(n, silent=True):
        for _ in range(n):
            step(1, silent=True); pos[0] += 1
            if IMPACT:      # net customer purchases move the latent price and its anchor for good
                log = sim.logger.trade_log; net = sum((1 if str(x['side']).lower() == 'buy' else -1) * float(x['quantity']) for x in log[seen[0]:]
                                                      if str(x.get('execution_source', 'routed_customer')) == 'routed_customer'); seen[0] = len(log)
                if net: k = math.exp(IMPACT * net * 1e-4); env._price *= k; env._price_anchor *= k
            if PRE < pos[0] <= shock + LONG: rec.append(quote())
    sim.simulate = simulate
    return sim

W._apply_preset_defaults, W.build_sim = _patched_defaults, _patched_build
CAP0 = W.ARM_CAPITAL
from tools.robustness.facility_arms import REALLOCATION_CAPITAL as REALLOCATION
# the quoter with all its capital on display, and both designs at several sizes
POOL0 = 680000.0      # opening reserves of the full pool, its reserves and wallets are 1.4 times this
EXTRA = {'dealer_full': ('dealer_of_last_resort', dict(arm_display_share=1.0))}
EXTRA |= {f'pool_x{x}': ('reserve', dict(arm_capital=x * POOL0)) for x in (0.125, 0.25, 0.5)}
EXTRA |= {f'ladder_d{q}': ('passive_book', dict(arm_display_qty=float(q), arm_display_share=0.0)) for q in (12, 25, 60)}
def wanted(cfg, arm):
    s = float(cfg.split('_')[1].split('+')[0])
    if arm in ('reserve_eqloss', 'passive_book_quarter') or arm in EXTRA: return s in EQLOSS
    if arm in ('reserve_175', 'reallocation_175'): return s == (14.4 if IS_CHF else 1.2)   # the episode of the pair
    return True

def job(t):
    cfg, arm, seed = t
    ov = dict(C[cfg]); base_arm = {'passive_book_full': 'passive_book', 'passive_book_quarter': 'passive_book', 'reserve_eqloss': 'reserve',
                                    'reserve_175': 'reserve', 'reallocation_175': 'reallocation'}.get(arm, EXTRA[arm][0] if arm in EXTRA else arm)
    if arm == 'passive_book_full': ov['arm_display_share'] = 1.0   # the ladder with all its capital on display
    if arm in EXTRA: ov.update(EXTRA[arm][1])
    if arm == 'reserve_eqloss': ov['arm_capital'] = EQLOSS[-ov['fundamental_shock_pct']]
    if arm in ('reserve_175', 'reallocation_175'): ov['arm_capital'] = REALLOCATION
    _state['ov'] = ov
    W.ARM_CAPITAL = CAP0 * (0.25 if arm == 'passive_book_quarter' else 1.0)   # the ladder with a quarter of the capital
    try:
        sim, shock = W.run(seed, base_arm, windows=WINDOWS)
        a = W.arm_window(sim, shock)
        rec = np.asarray(_state['rec'], float); m = shock - PRE
        late, rec = rec[m + SHORT:], rec[:m + SHORT]
        assert len(late) == LONG - SHORT
        def series(col, tag):
            pre, win = rec[:m, col], rec[m:, col]
            fin, pf = win[np.isfinite(win)], pre[np.isfinite(pre)]
            base = float(np.median(pf)) if pf.size else None
            return {tag + 'peak': float(fin.max()) if fin.size else None, tag + 'base': base,
                    tag + 'mean': float(fin.mean()) if fin.size else None,
                    tag + 'excess': float(np.maximum(0, fin - base).sum()) if fin.size and base is not None else None,
                    tag + 'unavailable': float(np.mean(~np.isfinite(win)))}
        gap = rec[m:, 4]; gap = gap[np.isfinite(gap)]
        # the same customer account against the latent price
        fair, price = {}, list(sim.logger.fair_price_series)
        for tr in sim.logger.trade_log:
            if str(tr.get('execution_source', 'routed_customer')) != 'routed_customer': continue
            t = int(tr['t'])
            if not shock <= t < shock + 150: continue
            q, x, p0 = float(tr['quantity']), float(tr['all_in_exec_price']), float(price[t])
            sg = 1 if str(tr['side']).lower() == 'buy' else -1
            row = fair.setdefault(W._absolute_size_bucket(q), {'notional': 0., 'cost': 0.})
            row['notional'] += q * p0; row['cost'] += sg * (x - p0) * q
        env = next(x.env for x in sim.traders if getattr(x, 'env', None) is not None)
        cap = np.asarray(env.dealer_capacity_history, float)[shock:shock + 150]
        rd = lambda v: round(v, 4) if math.isfinite(v) else None
        trades = [[int(x['t']) - shock, 1 if str(x['side']).lower() == 'buy' else -1, float(x['quantity']), float(x['all_in_exec_price']),
                   float(x.get('common_reference_price', float('nan'))), float(price[int(x['t'])]), 0 if x['venue'] == 'clob' else 1]
                  for x in sim.logger.trade_log
                  if str(x.get('execution_source', 'routed_customer')) == 'routed_customer' and shock <= int(x['t']) < shock + 150]
        lg, cut = sim.logger, slice(shock, shock + 150)
        refused = {v: {k: round(float(sum(x[cut])), 3) for k, x in d.items()} for v, d in lg.refusal_reason_volume.items()}
        # results of the calm window and of the seconds 150 to 600, then the loss of the pool by source from the shock
        def result(w):
            x = W.arm_window(sim, shock, w)
            return dict(result=rd(x.lp_operating_result), capital=rd(x.facility_capital))
        split = {}
        for n in (SHORT, LONG):
            for pool in sim.amm_pools.values():
                q = losses_by_source(pool, sim.logger.fair_price_series, shock, (0, n))
                h = sim.lp_providers[0].history
                split[n] = None if q is None else dict(opening=q['opening_value'], loss=q['loss'], fees=q['fees'], change=q['reserve_change'],
                    exits=int(sum(h.get('exits_gross', [])[shock:shock + n])), deployed=float(h['deployed_share'][shock + n - 1]))
        late_trades = [[int(x['t']) - shock, 1 if str(x['side']).lower() == 'buy' else -1, float(x['quantity']), float(x['all_in_exec_price']),
                        float(x.get('common_reference_price', float('nan'))), float(price[int(x['t'])]), 0 if x['venue'] == 'clob' else 1]
                       for x in sim.logger.trade_log if str(x.get('execution_source', 'routed_customer')) == 'routed_customer'
                       and shock + SHORT <= int(x['t']) < shock + LONG]
        venue = {} if not VENUES else dict(dealers2=[rd(r[5]) for r in rec[m:]], facility2=[rd(r[6]) for r in rec[m:]], pool_gap=[rd(r[7]) for r in rec[m:]], rt300=[rd(r[8]) for r in rec[m:]],
                                          dealers2_before=[rd(r[5]) for r in rec[:m]])
        extra = dict(venue, calm=result(CALM), late=result((SHORT, LONG)), split=split,
                     late_rt2=[rd(r[1]) for r in late], late_rt20=[rd(r[2]) for r in late], late_gap=[rd(r[4]) for r in late], late_trades=late_trades,
                     quoted_share=dict(zip(map(str, SIZES), np.mean(_state['big'], 0).tolist())),
                     path_before=[rd(r[1]) for r in rec[:m]])
        out = dict(rt2=[rd(r[1]) for r in rec[m:]], rt20=[rd(r[2]) for r in rec[m:]], rt1000=[rd(r[3]) for r in rec[m:]], gap=[rd(r[4]) for r in rec[m:]],
                   dealers_out=[rd(v) for v in cap], trades=trades, refused=refused, **series(0, 'old_'), **series(1, ''), **series(2, 'q20_'),
                   gap_mean=float(gap.mean()) if gap.size else None,
                   gap_absmax=float(np.abs(gap).max()) if gap.size else None,
                   withdrawal=float(np.nanmax(cap)), fair_buckets=fair, window=asdict(a), **extra)
    except Exception as e:
        out = dict(error=repr(e))
    return dict(cfg=cfg, arm=arm, seed=seed, over='latent', impact=IMPACT, **out)

if __name__ == '__main__':
    done = set()
    if os.path.exists(OPT.output):
        for l in open(OPT.output):
            r = json.loads(l)
            if 'error' not in r: done.add((r['cfg'], r['arm'], r['seed']))   # a failed run is repeated by the next call
    tasks = [(c, a, s) for c in OPT.settings for s in range(OPT.seeds[0], sum(OPT.seeds)) for a in OPT.arms if wanted(c, a) and (c, a, s) not in done]
    with Pool(OPT.workers) as p, open(OPT.output, 'a') as f:
        for r in p.imap_unordered(job, tasks, chunksize=2):
            if 'error' in r: print(r, file=sys.stderr)
            f.write(json.dumps(r) + '\n'); f.flush()
