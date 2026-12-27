"""Result of the pool by fee, in a calm and in a crisis window, on the matched capital.

    python replication/runs/fee_frontier.py OUT.jsonl --seeds 40042 300 --workers 4

The matched capital is the reserves of the pool and the wallets of its providers at the opening of the window.
Settings and fees are those of tools/robustness/figure_data.py.
"""
import argparse, json, os, sys, time
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from multiprocessing import Pool
import numpy as np
import tools.robustness.figure_data as G
from tools.robustness.lp_pnl_corrected import components

def run(task):
    fee, label, seed = task; a = G._args('reserve', seed, fee_bps=fee, preset=G.PRESET if label == 'crisis' else None); sim = G.build_sim(a)
    shock = int(a.shock_iter) if label == 'crisis' else G.N_ITER // 2; sim.simulate(shock, silent=True)
    ref = float(sim.logger.fair_price_series[-1]); pool = list(sim.amm_pools.values())[0]
    providers = [l for q in sim.lp_providers for l in getattr(q, 'providers', [])]
    capital = float(pool.x) * ref + float(pool.y) + sum(float(l.wallet_base) * ref + float(l.wallet_cash) for l in providers)
    sim.simulate(G.N_ITER - shock, silent=True)
    r = components(pool, np.asarray(sim.logger.fair_price_series, float), shock, (0, G.WINDOW))
    out = dict(fee=fee, label=label, seed=seed, K=capital)
    if r is None: return dict(out, net=0.0, v0=0.0, empty=True)      # every provider left before the window
    return dict(out, net=r[1] - r[0], v0=r[2])

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output')
    parser.add_argument('--seeds', nargs=2, type=int, default=(90042, 2), metavar=('FIRST', 'COUNT'))
    parser.add_argument('--workers', type=int, default=4)
    o = parser.parse_args(); t0 = time.time()
    done = {(r['fee'], r['label'], r['seed']) for r in map(json.loads, open(o.output))} if os.path.exists(o.output) else set()
    tasks = [(f, l, s) for f in G.FEE_GRID for l in ('calm', 'crisis') for s in range(o.seeds[0], sum(o.seeds)) if (f, l, s) not in done]
    with Pool(o.workers) as p, open(o.output, 'a', buffering=1) as f:
        for r in p.imap_unordered(run, tasks, chunksize=2): f.write(json.dumps(r) + '\n')
    print(len(tasks), 'runs', round(time.time() - t0), 's')
