"""Moments of the calm market that no acceptance test covers.

    python replication/runs/calm_moments.py OUT_DIR [reserve none] --seeds 42 100 --workers 4

No shock, the defaults of main.py, one hour of one second periods after a warm up of 400. The arm reserve is the
market of the acceptance tests, the arm none has no facility. The series by second are kept in OUT_DIR, the moments
go to OUT_DIR/moments.jsonl.
"""
import argparse, json, os, sys, time
from pathlib import Path
from multiprocessing import Pool
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); os.environ.setdefault('MPLBACKEND', 'Agg')
import numpy as np
import main as M
WARM, N, MIN = 400, 3600, 60

def run(task):
    OUT, arm, seed = task
    p = M.build_parser(); a = p.parse_args(['--facility-arm', arm, '--seed', str(seed), '--silent'])
    a.n_iter = WARM + N; a.no_plots = a.no_comparison = True
    M._auto_stress_around_shock(a); a.venue_choice_rule = M._resolve_main_routing(a, [])
    M._seed_all(seed); sim = M.build_sim(a); ex = sim.exchange
    flow = []
    mo, lo = ex.market_order, ex.limit_order
    def rec(f, order):
        q = float(order.qty); side = 1 if order.order_type == 'bid' else -1
        r = f(order); left = float(getattr(r, 'qty', order.qty) if r is not None and not isinstance(r, bool) else order.qty)
        if r is not False and q - left > 1e-9: flow.append(side * (q - left))
        return r
    ex.market_order = lambda o: rec(mo, o); ex.limit_order = lambda o: rec(lo, o)
    S = {k: [] for k in ('mid', 'fair', 'bid_qty', 'ask_qty', 'spread', 'net', 'gross', 'orders')}
    for _ in range(a.n_iter):
        flow.clear(); sim.simulate(1, silent=True)
        sp = ex.spread(); b, k = (sp['bid'], sp['ask']) if sp else (np.nan, np.nan)
        S['mid'].append((b + k) / 2); S['fair'].append(float(sim.logger.fair_price_series[-1]))
        S['spread'].append(1e4 * (k - b) / ((k + b) / 2))
        for side, px in (('bid', b), ('ask', k)):
            S[side + '_qty'].append(sum(float(o.qty) for o in ex.order_book[side] if abs(o.price - px) < 1e-9))
        S['net'].append(sum(flow)); S['gross'].append(sum(map(abs, flow))); S['orders'].append(len(flow))
    np.savez_compressed(f'{OUT}/{arm}_{seed}.npz', **{k: np.asarray(v, 'f8') for k, v in S.items()})
    c = [t for t in sim.logger.trade_log if t.get('execution_source', 'routed_customer') == 'routed_customer' and int(t['t']) >= WARM]
    return dict(arm=arm, seed=seed, customer_orders=len(c), customer_volume=sum(float(t['quantity']) for t in c), **moments(S))

def ac1(x):
    x = np.asarray(x) - np.mean(x); d = (x * x).sum(); return float((x[1:] * x[:-1]).sum() / d) if d > 0 else np.nan
def ols(y, X):
    X = np.column_stack([np.ones(len(y)), X]); b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b
    return b, 1 - e.var() / y.var()
def permanent(r, q, L=10, H=60):
    """Long run price effect of one unit of unexpected flow, from a bivariate VAR
    in returns and signed flow with contemporaneous flow in the price equation."""
    T = len(r); lag = lambda x: np.column_stack([x[L - j:T - j] for j in range(1, L + 1)])
    br, _ = ols(r[L:], np.column_stack([q[L:], lag(r), lag(q)])); bq, _ = ols(q[L:], np.column_stack([lag(r), lag(q)]))
    R, Q = np.zeros(H + L + 1), np.zeros(H + L + 1)
    for h in range(L, H + L + 1):
        pr, pq = R[h - L:h][::-1], Q[h - L:h][::-1]
        Q[h] = 1. if h == L else bq[1:1 + L] @ pr + bq[1 + L:] @ pq
        R[h] = br[1] * Q[h] + br[2:2 + L] @ pr + br[2 + L:] @ pq
    return float(R.sum()), float(br[1])
def moments(S):
    S = {k: np.asarray(v, float)[WARM - 1:] for k, v in S.items()}
    lm = 1e4 * np.log(S['mid']); ok = np.isfinite(lm)
    lm = np.interp(np.arange(len(lm)), np.flatnonzero(ok), lm[ok])
    r, q = np.diff(lm), S['net'][1:]; rf = np.diff(1e4 * np.log(S['fair']))
    rm, qm = r.reshape(-1, MIN).sum(1), q.reshape(-1, MIN).sum(1)
    b, r2 = ols(rm, qm); bs, r2s = ols(r, q); perm, imm = permanent(r, q)
    return dict(best_bid=float(S['bid_qty'][1:].mean()), best_ask=float(S['ask_qty'][1:].mean()),
        best_bid_median=float(np.median(S['bid_qty'][1:])), spread=float(np.nanmedian(S['spread'][1:])),
        impact_minute=float(b[1]), impact_minute_r2=float(r2), impact_second=float(bs[1]), impact_second_r2=float(r2s),
        impact_permanent=perm, impact_immediate=imm, flow_ac_minute=ac1(qm), flow_ac_second=ac1(q),
        flow_sign_ac=ac1(np.sign(q[q != 0])), return_ac_second=ac1(r), return_ac_minute=ac1(rm),
        vol_minute_mid=float(rm.std()), vol_minute_fair=float(rf.reshape(-1, MIN).sum(1).std()), vol_second_mid=float(r.std()), vol_second_fair=float(rf.std()),
        book_volume_per_second=float(S['gross'][1:].mean()), book_orders_per_minute=float(S['orders'][1:].mean() * MIN),
        net_flow_minute_sd=float(qm.std()), missing_mid=float(1 - ok.mean()))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output')
    parser.add_argument('arms', nargs='*', default=[], help='default: reserve none')
    parser.add_argument('--seeds', nargs=2, type=int, default=(90042, 2), metavar=('FIRST', 'COUNT'))
    parser.add_argument('--workers', type=int, default=4)
    o = parser.parse_args(); OUT, (s0, n), w, arms = o.output, o.seeds, o.workers, o.arms or ['reserve', 'none']; os.makedirs(OUT, exist_ok=True)
    path = f'{OUT}/moments.jsonl'; done = {(x['arm'], x['seed']) for x in map(json.loads, open(path))} if os.path.exists(path) else set()
    todo = [(OUT, a, s) for s in range(s0, s0 + n) for a in arms if (a, s) not in done]; t0 = time.time()
    with Pool(w) as p, open(path, 'a') as f:
        for x in p.imap_unordered(run, todo): f.write(json.dumps(x) + '\n'); f.flush()
    print(len(todo), 'runs', round(time.time() - t0), 's')
