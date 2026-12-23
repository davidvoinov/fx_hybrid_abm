"""Run the facility arms under any variation of the design.

One simulation is one row, measured over one or several windows that open at
the shock. Overrides are applied after the preset, so a value set here is the
value that runs even where the preset names the same parameter. The run ends
with the longest window, whatever its length.

    python tools/robustness/design_variations.py --arms none reserve \\
        --windows 150 600 1800 --seed-count 20 \\
        --set amm_arbitrage=limited amm_arbitrage_share=0.25 \\
        --output output/arbitrage_limited.json

    python tools/robustness/design_variations.py --arms none passive_book \\
        --match total_capital --set arm_display_share=1.0 arm_levels=20 \\
        arm_level_step_ticks=10 --output output/full_ladder.json

The capital of an order book arm is the published one unless overridden. The
reallocation arm runs at the smaller sum the dealers can fund, so it is not
comparable in size with the others.

Quoted cost is a round trip on one venue, the buy and the sell against the same
book or the same pool, and the market shows the cheaper venue of the two.
Adding the cheaper buy on one venue to the cheaper sell on another prices a
trade no customer makes, and turns negative whenever the venues disagree.
"""
import argparse
import json
import math
import os
import sys
from multiprocessing import Pool as ProcPool

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)

from main import (_apply_preset_defaults, _auto_stress_around_shock,
                  _resolve_main_routing, _seed_all, build_parser, build_sim,
                  json_dumps_strict)
from tools.robustness.facility_arms import (ARM_CAPITAL, ARM_SPREAD_BPS,
                                            OUTCOME_SIZE, PRESET,
                                            REALLOCATION_CAPITAL, _interval)
from tools.robustness.provider_losses import losses_by_source
from tools.robustness.signatures import model_signature
from tools.robustness.welfare_accounting import (execution_window,
                                                 withdrawal_window)

ARMS = ('none', 'reserve', 'reserve_frozen', 'dealer_of_last_resort',
        'passive_book', 'reallocation')
BOOK_ARMS = ('dealer_of_last_resort', 'passive_book')
WINDOW = 150
BASELINE_START = 200


def round_trip_bps(clob, pools, size, reference):
    """Cost of buying and selling ``size`` on one venue, for each venue."""
    def _cost(venue):
        buy, sell = venue.quote_buy(size), venue.quote_sell(size)
        gap = float(buy['exec_price']) - float(sell['exec_price'])
        # The book states its fee beside the price, the pool inside it.
        charged = 0.0 if venue is not clob else (
            float(buy.get('fee_bps', 0.0)) + float(sell.get('fee_bps', 0.0)))
        cost = gap / reference * 1e4 + charged
        # A side with nothing on it is quoted at an infinite price.
        return cost if math.isfinite(cost) else float('inf')

    book = _cost(clob)
    pool = min((_cost(pool) for pool in pools), default=float('inf'))
    return {'book': book, 'pool': pool, 'best': min(book, pool)}


def _displayed_base(arm):
    """Mean of the base the arm shows on its two sides."""
    shown = {'bid': 0.0, 'ask': 0.0}
    for order in arm.orders:
        shown[order.order_type] += max(0.0, float(order.qty))
    return 0.5 * (shown['bid'] + shown['ask'])


def _arguments(arm, seed, overrides):
    argv = ['--preset', PRESET, '--facility-arm', arm, '--arm-spread-bps',
            repr(ARM_SPREAD_BPS), '--seed', str(seed), '--silent']
    parser = build_parser()
    args = parser.parse_args(argv)
    _apply_preset_defaults(parser, args)
    if arm in BOOK_ARMS:
        args.arm_capital = ARM_CAPITAL
    elif arm == 'reallocation':
        args.arm_capital = REALLOCATION_CAPITAL
    for name, value in (overrides or {}).items():
        if not hasattr(args, name):
            raise ValueError(f'{name} is not a parameter of the model')
        setattr(args, name, value)
    args.venue_choice_rule = _resolve_main_routing(args, argv)
    return args


def _provider_window(sim, facility_path, shock, length):
    """Capital and result of whoever stands behind the facility."""
    if sim.amm_pools:
        pool = next(iter(sim.amm_pools.values()))
        split = losses_by_source(pool, sim.logger.fair_price_series, shock,
                                 (0, length))
        if split is None:
            return {}
        history = sim.lp_providers[0].history
        return {
            'provider_capital': split['opening_value'],
            'provider_result': (sum(split['fees'].values())
                                - sum(split['loss'].values())),
            'loss': split['loss'],
            'fees': split['fees'],
            'reserve_change': split['reserve_change'],
            'exits': int(sum(history.get('exits_gross', [])
                             [shock:shock + length])),
            'deployed_share': float(history['deployed_share']
                                    [shock + length - 1]),
        }
    if facility_path:
        cash, base, _ = (np.asarray(column, dtype=float)
                         for column in zip(*facility_path))
        price = np.asarray(sim.logger.fair_price_series, dtype=float)
        steps = np.arange(shock, shock + length)
        result = ((cash[steps] - cash[steps - 1])
                  + (base[steps] - base[steps - 1]) * price[steps]).sum()
        return {
            'provider_capital': float(cash[shock - 1]
                                      + base[shock - 1] * price[shock]),
            'provider_result': float(result),
            'displayed_base': float(np.mean([row[2] for row in facility_path
                                             [shock:shock + length]])),
        }
    return {}


def build_at_shock(arm, seed, overrides=None):
    """The market of one arm as it stands on the eve of the shock."""
    args = _arguments(arm, seed, overrides)
    args.n_iter = int(args.shock_iter)
    _auto_stress_around_shock(args)
    _seed_all(seed)
    sim = build_sim(args)
    sim.simulate(args.n_iter, silent=True)
    return sim


def simulate(arm, seed, windows=(WINDOW,), overrides=None, size=OUTCOME_SIZE,
             keep_path=False, return_sim=False):
    """One seed of one arm, measured over every window."""
    windows = sorted({int(length) for length in windows})
    args = _arguments(arm, seed, overrides)
    shock = int(args.shock_iter)
    # One period past the last window, which the published loss needs.
    args.n_iter = shock + windows[-1] + 1
    _auto_stress_around_shock(args)
    _seed_all(seed)
    sim = build_sim(args)
    facility = next((t for t in sim.traders
                     if getattr(t, 'is_facility_arm', False)), None)

    costs, facility_path = [], []
    for _ in range(args.n_iter):
        sim.simulate(1, silent=True)
        costs.append(round_trip_bps(sim.clob, sim.amm_pools.values(), size,
                                    float(sim.logger.fair_price_series[-1])))
        if facility is not None:
            facility_path.append((float(facility.cash), float(facility.assets),
                                  _displayed_base(facility)))

    best = np.asarray([cost['best'] for cost in costs])
    book = np.asarray([cost['book'] for cost in costs])
    calm = best[BASELINE_START:shock]
    calm = calm[np.isfinite(calm)]
    base = float(np.median(calm)) if calm.size else float('nan')
    row = {'arm': arm, 'seed': int(seed), 'baseline_cost': base,
           'windows': {}}
    if facility is not None:
        row['displayed_base_at_opening'] = facility_path[shock - 1][2]
    for length in windows:
        inside = best[shock:shock + length]
        quoted = inside[np.isfinite(inside)]
        on_book = book[shock:shock + length]
        on_book = on_book[np.isfinite(on_book)]
        notional, paid, _ = execution_window(sim, shock, (0, length))
        row['windows'][str(length)] = {
            'peak': float(quoted.max()) if quoted.size else float('nan'),
            'quoted_cost': float(quoted.mean()) if quoted.size else float('nan'),
            'excess': float(np.maximum(0.0, quoted - base).sum()),
            'book_only_peak': (float(on_book.max()) if on_book.size
                               else float('nan')),
            # Periods in which no venue fills the trade at any price.
            'unavailable_share': 1.0 - quoted.size / length,
            'realised_cost': (1e4 * paid / notional if notional > 0.0
                              else float('nan')),
            'customer_notional': notional,
            'dealer_withdrawal': withdrawal_window(sim, shock, (0, length)),
            **_provider_window(sim, facility_path, shock, length),
        }
    if keep_path:
        row['path'] = {key: [cost[key] for cost in costs]
                       for key in ('best', 'book', 'pool')}
    return (row, sim, shock) if return_sim else row


OUTCOMES = ('peak', 'quoted_cost', 'excess', 'realised_cost',
            'unavailable_share', 'provider_result')


def summarise(rows, windows):
    """Mean of each outcome by arm, and its paired difference from no facility."""
    by_arm = {}
    for row in rows:
        by_arm.setdefault(row['arm'], {})[row['seed']] = row
    control = by_arm.get('none', {})
    report = {}
    for arm, seeds in by_arm.items():
        report[arm] = {}
        for length in windows:
            entry = report[arm][str(length)] = {'seeds': len(seeds)}
            for outcome in OUTCOMES:
                def _read(row):
                    return float(row['windows'][str(length)]
                                 .get(outcome, float('nan')))
                values = [v for v in map(_read, seeds.values())
                          if math.isfinite(v)]
                if not values:
                    continue
                entry[outcome] = float(np.mean(values))
                if arm == 'none' or outcome == 'provider_result':
                    continue
                paired = [_read(row) - _read(control[seed])
                          for seed, row in seeds.items() if seed in control]
                mean, low, high = _interval([d for d in paired
                                             if math.isfinite(d)])
                entry[f'{outcome}_effect'] = {'mean': mean, 'low': low,
                                              'high': high}
    return report


def _worker(task):
    arm, seed, windows, overrides, size, keep_path = task
    return simulate(arm, seed, windows, overrides, size, keep_path)


def _parse_override(text):
    name, separator, value = text.partition('=')
    if not separator:
        raise argparse.ArgumentTypeError(f'{text!r} is not name=value')
    try:
        return name, json.loads(value)
    except json.JSONDecodeError:
        return name, value


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--arms', nargs='+', choices=ARMS,
                        default=['none', 'reserve'])
    parser.add_argument('--windows', nargs='+', type=int, default=[WINDOW],
                        help='window lengths in periods of one second')
    parser.add_argument('--set', nargs='+', type=_parse_override, default=[],
                        dest='overrides', metavar='NAME=VALUE',
                        help='model parameters, applied after the preset and '
                             'to every arm')
    parser.add_argument('--match', default=None,
                        help='matching rule for the order book arms, see '
                             'design_matching.py')
    parser.add_argument('--match-cost-bps', type=float, default=None,
                        help='cost within which the displayed_depth rule '
                             'counts the depth of the pool, by default half '
                             'the spread of the quoter')
    parser.add_argument('--size', type=float, default=OUTCOME_SIZE)
    parser.add_argument('--seed-start', type=int, default=42)
    parser.add_argument('--seed-count', type=int, default=20)
    parser.add_argument('--keep-path', action='store_true',
                        help='store the cost of every period of every run')
    parser.add_argument('--workers', type=int,
                        default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)

    overrides = dict(args.overrides)
    matched = {}
    if args.match:
        from tools.robustness.design_matching import matched_overrides
        quoters = [arm for arm in args.arms if arm in BOOK_ARMS]
        if len(quoters) != 1:
            parser.error('--match needs exactly one order book arm')
        matched = matched_overrides(args.match, arm=quoters[0],
                                    overrides=overrides,
                                    cost_bps=args.match_cost_bps,
                                    workers=args.workers)
    seeds = range(args.seed_start, args.seed_start + args.seed_count)
    tasks = [(arm, seed, tuple(args.windows),
              {**overrides, **matched.get(arm, {})}, args.size, args.keep_path)
             for arm in args.arms for seed in seeds]
    with ProcPool(processes=args.workers) as pool:
        rows = pool.map(_worker, tasks, chunksize=1)
    report = {
        'preset': PRESET, 'model_signature': model_signature(),
        'windows': args.windows, 'size': args.size, 'overrides': overrides,
        'match': args.match, 'matched': matched,
        'summary': summarise(rows, args.windows), 'rows': rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as handle:
        handle.write(json_dumps_strict(report, indent=1) + '\n')
    for arm, by_window in report['summary'].items():
        for length, entry in by_window.items():
            print(arm, length, {name: round(value, 4)
                                for name, value in entry.items()
                                if isinstance(value, float)})
    return report


if __name__ == '__main__':
    main()
