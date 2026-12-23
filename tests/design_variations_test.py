"""The measurements that go with the design variations.

A split of the provider loss is only useful if it adds up to the loss the
published measurement reports, a matching rule only if the arms are equal in
the quantity it names, and a round trip only if both legs are on one venue.
"""
import math

import pytest

from AgentBasedModel.venues.amm import HFMMPool
from main import CRISIS_PRESET, PRESETS
from tools.robustness import design_variations as D
from tools.robustness.design_matching import (depth_within, matched_overrides,
                                              solve_equal_loss)
from tools.robustness.lp_pnl_corrected import components
from tools.robustness.provider_losses import losses_by_source


# The episode differs between the pairs, and with it the size of the shock.
SHOCK_PCT = PRESETS[CRISIS_PRESET]['fundamental_shock_pct']


@pytest.fixture(scope='module')
def crisis():
    row, sim, shock = D.simulate('reserve', 42, windows=(50, 150),
                                 return_sim=True)
    return row, sim, shock


# ---- losses by source ----------------------------------------------------

@pytest.mark.parametrize('window', [(-200, -50), (0, 150)])
def test_the_split_adds_up_to_the_published_loss_and_fees(crisis, window):
    _, sim, shock = crisis
    pool, prices = sim.amm_pools['hfmm'], sim.logger.fair_price_series
    split = losses_by_source(pool, prices, shock, window)
    loss, fees, opening = components(pool, prices, shock, window)
    assert split['opening_value'] == pytest.approx(opening)
    assert sum(split['loss'].values()) == pytest.approx(loss, abs=1e-6 * opening)
    assert sum(split['fees'].values()) == pytest.approx(fees, abs=1e-9 * opening)
    assert split['loss']['unattributed'] == pytest.approx(0.0, abs=1e-6)


def test_the_change_in_reserve_value_is_fully_accounted_for(crisis):
    _, sim, shock = crisis
    pool, prices = sim.amm_pools['hfmm'], sim.logger.fair_price_series
    change = losses_by_source(pool, prices, shock, (0, 150))['reserve_change']
    first, last = shock, shock + 150
    opening = pool.x_history[first] * prices[first - 1] + pool.y_history[first]
    closing = pool.x_history[last] * prices[last - 1] + pool.y_history[last]
    assert sum(change.values()) == pytest.approx(closing - opening, abs=1e-6)
    assert change['withdrawals'] < 0.0


def test_hand_made_trades_land_in_their_own_column():
    pool = HFMMPool(x=1_000.0, y=100_000.0, A=18.0, fee=0.0, rate=100.0)
    pool.execute_sell(10.0)
    received = 100_000.0 - pool.y
    pool.record_state()
    pool.remove_liquidity(0.5)
    pool.record_state()
    pool.record_state()
    split = losses_by_source(pool, [90.0, 90.0, 90.0, 90.0], 0, (0, 2))
    assert split['loss']['customer'] == pytest.approx(received - 10.0 * 90.0)
    assert split['loss']['arbitrage'] == 0.0
    assert split['reserve_change']['withdrawals'] == pytest.approx(
        -(505.0 * 90.0 + (100_000.0 - received) / 2))


# ---- matching ------------------------------------------------------------

def test_depth_within_is_the_size_that_costs_the_declared_amount():
    pool = HFMMPool(x=3_400.0, y=340_000.0, A=18.0, fee=0.0001, rate=100.0)
    depth = depth_within(pool, 1.7345)
    assert pool.quote_buy(depth)['cost_bps'] == pytest.approx(1.7345, abs=0.01)
    assert pool.quote_sell(depth)['cost_bps'] == pytest.approx(1.7345, abs=0.01)


def test_equal_loss_finds_the_capital_that_loses_the_target():
    capital = solve_equal_loss(lambda k: 2e-3 * k, target=100.0,
                               low=1_000.0, high=1_000_000.0)
    assert capital == pytest.approx(50_000.0, rel=0.02)


def test_equal_loss_refuses_a_target_outside_the_range():
    with pytest.raises(ValueError, match='outside'):
        solve_equal_loss(lambda k: 2e-3 * k, target=1e9,
                         low=1_000.0, high=1_000_000.0)


def test_capital_rules_size_the_quoter_and_leave_the_pool_alone():
    total = matched_overrides('total_capital', pilot_seeds=(90042,))
    assert total == {'dealer_of_last_resort': {'arm_capital': D.ARM_CAPITAL}}
    pool_only = matched_overrides('pool_capital', pilot_seeds=(90042,))
    # Reserves of 3,400 base at 100 and as much in quote open the run. How far
    # providers move them before the shock depends on the volatility of the
    # pair, and they cannot commit more than they own.
    assert set(pool_only) == {'dealer_of_last_resort'}
    assert 600_000 < pool_only['dealer_of_last_resort']['arm_capital'] < D.ARM_CAPITAL


def test_the_depth_rule_shows_what_the_pool_offers_within_the_same_cost():
    shown = []
    for cost_bps in (None, 10.0):
        matched = matched_overrides('displayed_depth', pilot_seeds=(90042,),
                                    cost_bps=cost_bps)['dealer_of_last_resort']
        assert matched['arm_capital'] == D.ARM_CAPITAL
        row = D.simulate('dealer_of_last_resort', 90042, windows=(20,),
                         overrides=matched)
        assert row['displayed_base_at_opening'] == pytest.approx(
            matched['arm_display_qty'], abs=1.0)
        shown.append(matched['arm_display_qty'])
    # The pool has a slope, so a wider band holds more of it.
    assert shown[1] > 5 * shown[0]


def test_the_loss_rule_sizes_the_pool_to_the_loss_of_the_quoter():
    seeds = (90042, 90043)
    matched = matched_overrides('expected_loss', pilot_seeds=seeds, workers=2)

    def _loss(arm):
        return -sum(D.simulate(arm, seed, windows=(150,),
                               overrides=matched[arm])
                    ['windows']['150']['provider_result'] for seed in seeds)
    assert matched['dealer_of_last_resort'] == {'arm_capital': D.ARM_CAPITAL}
    assert _loss('reserve') == pytest.approx(_loss('dealer_of_last_resort'),
                                             rel=0.05)


def test_an_unknown_matching_rule_is_refused():
    with pytest.raises(ValueError, match='matching rule'):
        matched_overrides('equal_everything', pilot_seeds=(1,))


# ---- runner --------------------------------------------------------------

def test_a_round_trip_never_mixes_two_venues():
    class Book:
        def quote_buy(self, q):
            return {'exec_price': 100.10, 'fee_bps': 0.0}

        def quote_sell(self, q):
            return {'exec_price': 100.08, 'fee_bps': 0.0}

    class Pool:
        def quote_buy(self, q):
            return {'exec_price': 100.03}

        def quote_sell(self, q):
            return {'exec_price': 99.99}

    # Buying from the pool and selling to the book would show a profit.
    cost = D.round_trip_bps(Book(), [Pool()], 2.0, 100.0)
    assert cost == {'book': pytest.approx(2.0), 'pool': pytest.approx(4.0),
                    'best': pytest.approx(2.0)}


def test_every_window_is_measured_and_a_longer_one_extends_the_run(crisis):
    row, sim, shock = crisis
    assert set(row['windows']) == {'50', '150'}
    assert len(sim.logger.fair_price_series) > shock + 150
    assert row['windows']['150']['peak'] >= row['windows']['50']['peak']
    assert row['windows']['150']['peak'] > 0.0


def test_an_override_wins_over_the_preset():
    # The preset sets the shock and the trade cap, and a command line flag at
    # the parser default is silently replaced by it.
    small = D.simulate('none', 42, windows=(5,), return_sim=True,
                       overrides={'fundamental_shock_pct': -0.3})[1]
    large = D.simulate('none', 42, windows=(5,), return_sim=True)[1]
    def fall(sim):
        path = sim.logger.fair_price_series
        return 100.0 * (path[350] / path[349] - 1.0)
    assert fall(large) - fall(small) == pytest.approx(SHOCK_PCT + 0.3, abs=0.05)


def test_a_misspelt_override_is_refused():
    with pytest.raises(ValueError, match='no_such_option'):
        D.simulate('none', 42, windows=(5,), overrides={'no_such_option': 1})


def test_the_quoter_result_is_its_change_in_value_net_of_repricing():
    row = D.simulate('dealer_of_last_resort', 42, windows=(150,))
    window = row['windows']['150']
    # Half the capital is base, and like that of the pool it is valued at the
    # first price of the window, which already carries the shock.
    repricing = 0.5 * D.ARM_CAPITAL * SHOCK_PCT / 100.0
    assert window['provider_capital'] == pytest.approx(
        D.ARM_CAPITAL + repricing, rel=0.03)
    assert math.isfinite(window['provider_result'])
    # Struck against holding, the result does not contain that repricing.
    assert abs(window['provider_result']) < 0.25 * abs(repricing)
