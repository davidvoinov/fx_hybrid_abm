"""A trader pushes the dealers' price in calm trading and sells to the pool.

Step 1: buy or sell units in the dealer book as the last action of a second.
Step 2: unwind through the pool as the first action of each second, 20 units at
a time. The latent price has no shock. Runs without the trader (size 0) use the
same seeds and are subtracted in tables/dealer_push.py.

    python replication/runs/dealer_push.py OUT.jsonl --seeds 42 100 --workers 4 [--impact 0.04]
"""
import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(name, '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import tools.robustness.design_variations as variations
from AgentBasedModel.utils.orders import Order
from tools.robustness.signatures import model_signature

START = 350                      # the usual second of the shock, which stays away here
WINDOWS = (150, 300, 600)
SLICE = 20.0                     # units a second to the pool
SIZES = (0.5, 0.75, 0.9, 0.95, 'left10', 'left5', 'left1', 'all')   # share of the quoted side, all but 10, 5 or 1 units, every unit


def push(seed, side, size, impact):
    args = variations._arguments('reserve', seed, {'fundamental_shock_pct': 0.0})
    args.shock_iter, args.n_iter = 50_000, START + WINDOWS[-1] + 1
    variations._auto_stress_around_shock(args)
    variations._seed_all(seed)
    sim = variations.build_sim(args)
    pool, fast, env = next(iter(sim.amm_pools.values())), sim.arbitrageur, sim.env
    s = dict(t=-1, cash=0.0, held=0.0, seen=0, net=0.0)
    out = dict(seed=seed, side=side, size=size, impact=impact, bought=0.0)
    step = env.step

    def first_in_second():
        result = step()
        s['t'] += 1
        if s['t'] > START and s['held'] > 1e-6:
            units = min(SLICE, s['held'])
            done = (pool.execute_sell if side > 0 else pool.execute_buy)(units)
            if math.isfinite(done['cost_bps']):
                s['cash'] += side * done['delta_y']
                s['held'] -= units
                s['net'] -= side * units
                out['last_sale'] = s['t'] - START
        return result

    env.step = first_in_second
    price = lambda: float(sim.clob.mid_price())
    centre = []
    left_side = lambda: len(list(sim.exchange.order_book['ask' if side > 0 else 'bid']))
    for _ in range(args.n_iter):
        sim.simulate(1, silent=True)
        if s['t'] == START and size:
            book = sim.exchange.order_book['ask' if side > 0 else 'bid']
            depth = sum(order.qty for order in book)
            units = (depth if size == 'all' else int(size * depth) if isinstance(size, float)
                     else int(depth) - int(size[4:]))
            before, orders = price(), sorted((abs(1e4 * (o.price / price() - 1)), o.qty) for o in book)
            order = Order(book.last.price, units, 'bid' if side > 0 else 'ask', None)
            left = sim.exchange.market_order(order).qty
            paid = sum(f['quantity'] * f['price'] for f in order.fills)
            s['cash'] -= side * paid
            s['held'] = s['net'] = float(units - left)
            s['net'] *= side
            out.update(bought=s['held'], depth=float(depth), paid_bps=1e4 * side * (paid / s['held'] / before - 1),
                       jump_bps=(1e4 * side * (price() / before - 1) if left_side() else None),
                       orders=len(orders), far_bps=orders[-1][0], far_units=float(orders[-1][1]))
        if impact:   # net purchases of customers and of the trader move the latent price for good
            log = sim.logger.trade_log
            net = s['net'] + sum((1 if str(x['side']).lower() == 'buy' else -1) * float(x['quantity'])
                                 for x in log[s['seen']:]
                                 if str(x.get('execution_source', 'routed_customer')) == 'routed_customer')
            s['seen'], s['net'] = len(log), 0.0
            if net:
                k = math.exp(impact * net * 1e-4)
                env._price *= k
                env._price_anchor *= k
        if s['t'] >= START - 1:
            centre.append(float(pool.rate))
    fair = [float(p) for p in sim.logger.fair_price_series]
    moves = [1e4 * side * (c / centre[0] - 1) for c in centre[:62]]
    out['centre_bps'] = max(moves, key=abs)                          # largest move of the centre within a minute
    out['centre_second'] = next((i - 1 for i, m in enumerate(moves) if abs(m) > 1), None)
    for w in WINDOWS:
        q = variations.losses_by_source(pool, sim.logger.fair_price_series, START, (0, w))
        out[f'pool_{w}'] = sum(q['fees'].values()) - sum(q['loss'].values())
        out['capital'] = q['opening_value']
    out['trader'] = s['cash']
    out['left'] = s['held']
    out['fast'] = float(fast.cash + fast.assets * fair[-1])
    return out


def job(task):
    try:
        return push(*task)
    except Exception as error:
        return dict(zip(('seed', 'side', 'size', 'impact'), task), error=repr(error))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output')
    parser.add_argument('--seeds', nargs=2, type=int, default=(90042, 2))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--impact', type=float, default=0.0)
    args = parser.parse_args()
    seeds = range(args.seeds[0], sum(args.seeds))
    tasks = [(s, side, size, args.impact) for s in seeds
             for side, size in [(1, 0)] + [(d, z) for z in SIZES for d in (1, -1)]]
    done = set()                 # a stopped batch goes on where it ended, half a line is cut off
    if os.path.exists(args.output):
        with open(args.output, 'rb') as old:
            data = old.read()
        data = data[:data.rfind(b'\n') + 1]
        with open(args.output, 'wb') as new:
            new.write(data)
        done = {(r['seed'], r['side'], r['size'], r['impact']) for r in map(json.loads, data.splitlines())
                if 'error' not in r}
    tasks = [task for task in tasks if task not in done]
    start, bad, sig = time.time(), 0, model_signature()
    with Pool(args.workers, maxtasksperchild=50) as workers, open(args.output, 'a') as out:
        for row in workers.imap_unordered(job, tasks, chunksize=4):
            bad += 'error' in row
            out.write(json.dumps({**row, 'sig': sig}) + '\n')
    print(f'{len(tasks)} runs, {bad} errors, {time.time() - start:.0f} s, model {sig}')
