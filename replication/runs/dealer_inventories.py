"""Inventories of the dealers through a run without a facility, by the size of their own client flow.

    python replication/runs/dealer_inventories.py OUT.pickle --seeds 42 100 --workers 4

Read by replication/tables/dealer_inventories.py, which gives the correlation of the inventories. EUR/USD branch.
"""
import argparse, os, pickle, sys
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from multiprocessing import Pool
import numpy as np
import tools.robustness.figure_data as G

def run(task):
    flow, label, seed = task; a = G._args('none', seed, preset=G.PRESET if label == 'crisis' else None); a.mm_client_flow_intensity = flow
    sim = G.build_sim(a); shock = int(a.shock_iter) if label == 'crisis' else G.N_ITER // 2; dealers = sim._market_makers()
    stock, out, cost = [], [], []
    for _ in range(G.N_ITER):
        sim.simulate(1, silent=True); stock.append([float(m.assets) for m in dealers])
        out.append(sum(getattr(m, 'mm_state', 'active') == 'withdrawn' for m in dealers))
        cost.append(sim.clob.cost_bps(2.0, 'buy') + sim.clob.cost_bps(2.0, 'sell'))
    return task, shock, np.array(stock, 'f4'), np.array(out, 'i1'), np.array(cost, 'f4')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output')
    parser.add_argument('--seeds', nargs=2, type=int, default=(90042, 2), metavar=('FIRST', 'COUNT'))
    parser.add_argument('--workers', type=int, default=4)
    o = parser.parse_args()
    tasks = [(g, l, s) for s in range(o.seeds[0], sum(o.seeds)) for l in ('crisis', 'calm') for g in (0., 1., 4.)]
    with Pool(o.workers) as p: rows = list(p.imap_unordered(run, tasks))
    with open(o.output, 'wb') as f: pickle.dump(rows, f)
