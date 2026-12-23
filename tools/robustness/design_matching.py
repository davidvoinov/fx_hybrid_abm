"""Rules for making an order book arm comparable with the reserve priced pool.

    total_capital    the pool and the wallets of its providers, the rule the
                     published comparison uses
    pool_capital     the reserves of the pool alone, wallets left out
    displayed_depth  the published capital, showing on each side the quantity
                     the pool fills within a declared cost, by default half
                     the spread of the quoter
    expected_loss    the published capital in the quoter, and a pool sized so
                     that its providers give up on average what the quoter does
                     over the crisis window

The last three are read off pilot runs on seeds of their own, so the arms are
fixed before the seeds they are compared on are touched.

The loss rule sizes the pool because the quoter cannot be sized to it. The
quoter loses to the orders that reach it, and past a small size more capital
draws no more of them, so its loss levels off below that of the calibrated
pool. The loss of the pool grows with its reserves, since arbitrage trades in
proportion to them.
"""
import math
import os
import sys
from multiprocessing import Pool as ProcPool

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)

from tools.robustness.design_variations import (ARM_CAPITAL, ARM_SPREAD_BPS,
                                                WINDOW, build_at_shock,
                                                simulate)

RULES = ('total_capital', 'pool_capital', 'displayed_depth', 'expected_loss')
PILOT_SEEDS = tuple(range(90042, 90062))
# Below about a twentieth of the published capital one institutional order can
# empty the pool, and its loss stops growing with its size.
SMALLEST_POOL = 0.05


def depth_within(pool, cost_bps):
    """Base the pool fills on a side at no more than this cost, fee included."""
    return 0.5 * (pool.volume_slippage_max_Q(cost_bps, side='buy')
                  + pool.volume_slippage_max_Q(cost_bps, side='sell'))


def solve_equal_loss(loss_at, target, low, high, tolerance=0.02, steps=20):
    """Capital in ``[low, high]`` whose loss is the target, by bisection.

    The loss has to grow with capital, as that of the pool does.
    """
    if not loss_at(low) <= target <= loss_at(high):
        raise ValueError(f'the target loss {target:,.0f} is outside the range '
                         f'reached between {low:,.0f} and {high:,.0f}')
    for _ in range(steps):
        middle = math.sqrt(low * high)
        loss = loss_at(middle)
        if abs(loss - target) <= tolerance * abs(target):
            break
        if loss < target:
            low = middle
        else:
            high = middle
    return middle


def _pool_at_opening(task):
    """Value of the reserves on the eve of the shock, and the depth on offer."""
    seed, overrides, cost_bps = task
    sim = build_at_shock('reserve', seed, overrides)
    pool = next(iter(sim.amm_pools.values()))
    value = pool.x * float(sim.logger.fair_price_series[-1]) + pool.y
    return value, depth_within(pool, cost_bps)


def _loss(task):
    arm, seed, overrides = task
    row = simulate(arm, seed, windows=(WINDOW,), overrides=overrides)
    return -row['windows'][str(WINDOW)]['provider_result']


def matched_overrides(rule, arm='dealer_of_last_resort', overrides=None,
                      pilot_seeds=PILOT_SEEDS, cost_bps=None, workers=1):
    """Parameters of each arm that put the two on an equal footing.

    ``arm`` is the order book arm. An arm absent from the result runs as it
    would without the rule. ``overrides`` are the variations both arms run
    under, and ``cost_bps`` the band the depth rule measures the pool in.
    """
    if rule not in RULES:
        raise ValueError(f'unknown matching rule {rule!r}, '
                         f'expected one of {RULES}')
    quoter = {'arm_capital': ARM_CAPITAL}
    if rule == 'total_capital':
        return {arm: quoter}
    overrides = dict(overrides or {})
    cost_bps = 0.5 * ARM_SPREAD_BPS if cost_bps is None else float(cost_bps)
    with ProcPool(processes=workers) as pool:
        if rule == 'expected_loss':
            def _mean_loss(which, capital):
                return float(np.mean(pool.map(_loss, [
                    (which, seed, {**overrides, 'arm_capital': capital})
                    for seed in pilot_seeds], chunksize=1)))
            capital = solve_equal_loss(
                lambda k: _mean_loss('reserve', k),
                target=_mean_loss(arm, ARM_CAPITAL),
                low=SMALLEST_POOL * ARM_CAPITAL, high=2.0 * ARM_CAPITAL)
            return {arm: quoter, 'reserve': {'arm_capital': float(capital)}}
        readings = pool.map(_pool_at_opening,
                            [(seed, overrides, cost_bps)
                             for seed in pilot_seeds], chunksize=1)
    value, depth = (float(np.mean(column)) for column in zip(*readings))
    if rule == 'pool_capital':
        return {arm: {'arm_capital': value}}
    return {arm: {**quoter, 'arm_display_qty': depth, 'arm_display_share': 0.0}}
