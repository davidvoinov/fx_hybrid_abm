"""Design variations of the facility, all of them off in the primary model.

Each option changes one thing about the market. The checks below hold every
option to its own definition: a displayed share that is the share displayed,
a delay that is the number of periods it names, and a split of the provider
loss whose parts add up to the total.
"""
import pytest

import main as M
from AgentBasedModel.agents.agents import AMMArbitrageur
from AgentBasedModel.agents.lp_endogenous import EndogenousLP, LPPopulation
from AgentBasedModel.venues.amm import CPMMPool, HFMMPool


def _build(*flags, seed=42, n_iter=400, **after_preset):
    argv = ['--preset', M.CRISIS_PRESET, '--seed', str(seed),
            '--n-iter', str(n_iter), '--silent', *flags]
    parser = M.build_parser()
    args = parser.parse_args(argv)
    M._apply_preset_defaults(parser, args)
    for key, value in after_preset.items():
        assert hasattr(args, key), key
        setattr(args, key, value)
    args.venue_choice_rule = M._resolve_main_routing(args, argv)
    M._auto_stress_around_shock(args)
    M._seed_all(seed)
    return M.build_sim(args)


def _hfmm(**kwargs):
    return HFMMPool(x=1_000.0, y=100_000.0, A=18.0, fee=0.0001, rate=100.0,
                    **kwargs)


class _Book:
    """A book with a mid that the test moves by hand."""

    def __init__(self, price=100.0):
        self.price = float(price)

    def mid_price(self):
        return self.price

    def quoted_spread_bps(self):
        return 1.0


# ---- fees ----------------------------------------------------------------

@pytest.mark.parametrize('rule, ratio, multiple', [
    ('linear', 3.0, 3.0),
    ('quadratic', 3.0, 9.0),
    ('quadratic', 0.5, 0.25),
    ('threshold', 1.9, 1.0),
    ('threshold', 2.0, 7.0),
])
def test_each_fee_rule_scales_the_base_fee_as_declared(rule, ratio, multiple):
    pool = _hfmm(dynamic_fee=True, fee_rule=rule, fee_floor=0.0, fee_cap=1.0,
                 fee_threshold_ratio=2.0, fee_threshold_multiple=7.0)
    pool.update_fee(0.01 * ratio, 0.01)
    assert pool.fee == pytest.approx(0.0001 * multiple)


def test_an_unknown_fee_rule_is_refused():
    with pytest.raises(ValueError, match='fee rule'):
        _hfmm(dynamic_fee=True, fee_rule='cubic')


def test_the_fee_ceiling_follows_the_declared_multiple():
    sim = _build('--dynamic-fee', '--fee-rule', 'quadratic',
                 '--fee-cap-multiple', '20')
    pool = sim.amm_pools['hfmm']
    pool.update_fee(0.10, 0.01)
    assert pool.fee == pytest.approx(20 * 0.0001)


# ---- provider exit -------------------------------------------------------

def _provider(**kwargs):
    return EndogenousLP(outside_option=0.0, tokens=100.0, exit_patience=50,
                        **kwargs)


def _decide_after(lp, period_return, t):
    lp.record_return(period_return)
    return lp.decide(-1e-3, t)


def test_a_provider_with_a_loss_limit_leaves_once_the_loss_reaches_it():
    lp = _provider(exit_loss_limit=0.01)
    decisions = [_decide_after(lp, -0.004, t) for t in range(1, 4)]
    assert decisions[0] != -1.0 and decisions[1] != -1.0
    assert decisions[2] == -1.0


def test_a_provider_without_a_loss_limit_waits_out_its_patience():
    lp = _provider()
    assert all(_decide_after(lp, -0.2, t) != -1.0 for t in range(1, 50))
    assert _decide_after(lp, -0.2, 50) == -1.0


def test_freezing_provider_capital_disarms_the_loss_limit():
    sim = _build('--facility-arm', 'reserve_frozen',
                 '--amm-lp-exit-loss-limit', '1e-9')
    sim.simulate(400, silent=True)
    history = sim.lp_providers[0].history
    assert sum(history['exits_gross'][351:]) == 0


@pytest.mark.parametrize('dispersion, low, high', [(0.0, 200, 200),
                                                   (0.5, 100, 300)])
def test_patience_dispersion_sets_the_range_of_patience(dispersion, low, high):
    import types
    env = types.SimpleNamespace(fair_price=100.0)
    population = LPPopulation(_hfmm(), env, n_providers=200, n_entrants=0,
                              exit_patience=200, patience_dispersion=dispersion)
    patience = [lp.exit_patience for lp in population.providers]
    assert min(patience) >= low and max(patience) <= high
    assert max(patience) - min(patience) >= 0.9 * (high - low)


def test_the_redemption_cap_bounds_what_leaves_in_one_period():
    import types
    env = types.SimpleNamespace(fair_price=100.0)
    left = {}
    for cap in (0.5, 0.9):
        pool = _hfmm()
        population = LPPopulation(pool, env, n_providers=2, n_entrants=0,
                                  redemption_cap=cap)
        leaver = population.providers[0]
        leaver.pending_burn, leaver.tokens = 0.95 * population.total_supply, 0.0
        population.providers[1].tokens = 0.05 * population.total_supply
        population._serve_redemptions(100.0)
        left[cap] = 1.0 - pool.x / 1_000.0
    assert left[0.5] == pytest.approx(0.5)
    assert left[0.9] == pytest.approx(0.9)


# ---- losses by source ----------------------------------------------------

@pytest.mark.parametrize('make', [
    _hfmm, lambda: CPMMPool(x=1_000.0, y=100_000.0, fee=0.0001)])
def test_the_pool_books_each_trade_under_the_party_that_made_it(make):
    pool = make()
    pool.execute_buy(10.0)
    x_after_customer = pool.x
    traded = pool.arbitrage_to_target(105.0)
    assert traded > 0.0
    x_after_arbitrage = pool.x
    pool.remove_liquidity(0.1)
    pool.record_state()
    customer, arbitrage = (pool.source_history[s]
                           for s in ('customer', 'arbitrage'))
    assert customer['dx'] == [pytest.approx(-10.0)]
    assert arbitrage['dx'] == [pytest.approx(x_after_arbitrage - x_after_customer)]
    assert customer['fee_quote'][0] > 0.0 and customer['fee_base'] == [0.0]
    pool.record_state()
    assert customer['dx'][1] == 0.0 and arbitrage['dx'][1] == 0.0


def test_a_customer_trade_after_arbitrage_is_booked_to_the_customer():
    pool = _hfmm()
    pool.arbitrage_to_target(101.0)
    pool.execute_sell(5.0)
    pool.record_state()
    assert pool.source_history['customer']['dx'][0] == pytest.approx(
        5.0 * (1 - 0.0001))


# ---- arbitrage -----------------------------------------------------------

def _arbitrage_once(mode, target=103.0, **kwargs):
    pool = _hfmm()
    book = _Book(target)
    trader = AMMArbitrageur(book, {'hfmm': pool}, trade_fraction_cap=0.05,
                            cash_buffer_ratio=0.02, asset_buffer_ratio=0.02,
                            mode=mode, **kwargs)
    trader.arbitrage()
    return pool, trader


def test_arbitrage_off_leaves_the_pool_untouched():
    pool, trader = _arbitrage_once('off')
    assert (pool.x, pool.y, pool.rate) == (1_000.0, 100_000.0, 100.0)
    assert trader.period_trades == []


def test_limited_arbitrage_trades_the_declared_share_of_the_cap():
    pool, _ = _arbitrage_once('limited', capacity_share=0.1)
    assert 1_000.0 - pool.x == pytest.approx(0.05 * 0.1 * 1_000.0)


def test_free_arbitrage_trades_past_the_wallet_and_the_cap():
    # The wallet holds 2,000 of quote, which buys just under 20 units at 100.
    # Closing a ten per cent gap takes more than the cap of 50 as well.
    bound, _ = _arbitrage_once('calibrated', target=110.0)
    assert 1_000.0 - bound.x < 20.0
    pool, trader = _arbitrage_once('free', target=110.0)
    bought = 1_000.0 - pool.x
    assert bought > 50.0
    assert trader.period_trades[0]['quantity'] == pytest.approx(bought)
    assert trader.cash == pytest.approx(
        2_000.0 - (pool.y - 100_000.0) / (1 - 0.0001))


def test_the_book_sees_the_same_arbitrage_capacity_in_every_mode():
    caps = {(t.trade_fraction_cap, t.max_correction_pct) for _, t in (
        _arbitrage_once(mode) for mode in ('calibrated', 'limited', 'off',
                                           'free'))}
    assert len(caps) == 1


def test_oracle_repeg_moves_the_curve_without_any_arbitrage():
    pool, _ = _arbitrage_once('off', oracle_repeg=True)
    assert pool.rate == pytest.approx(103.0)
    assert pool.x == 1_000.0 and pool.y == 100_000.0


def test_an_unknown_arbitrage_mode_is_refused():
    with pytest.raises(ValueError, match='arbitrage mode'):
        _arbitrage_once('sometimes')


# ---- reference price -----------------------------------------------------

def _reference_path(prices, **kwargs):
    book = _Book()
    trader = AMMArbitrageur(book, {}, **kwargs)
    seen = []
    for price in prices:
        book.price = price
        seen.append(trader.observed_reference())
    return seen


def test_a_delayed_reference_is_the_price_of_that_many_periods_ago():
    assert _reference_path([100.0, 101.0, 102.0, 103.0],
                           reference_delay=2) == [100.0, 100.0, 100.0, 101.0]


def test_a_biased_reference_is_off_by_the_declared_basis_points():
    assert _reference_path([100.0], reference_bias_bps=-5.0) == [
        pytest.approx(99.95)]


def test_a_noisy_reference_has_the_declared_dispersion():
    import random
    import statistics
    seen = _reference_path([100.0] * 4_000, reference_noise_bps=2.0,
                           reference_rng=random.Random(1))
    errors = [(value / 100.0 - 1.0) * 1e4 for value in seen]
    assert statistics.pstdev(errors) == pytest.approx(2.0, rel=0.05)
    assert abs(statistics.mean(errors)) < 0.15


def test_reference_noise_leaves_the_paths_of_other_agents_alone():
    """The noise has its own stream, so before it moves the pool enough to
    change a trade the latent price path is the one of the clean run."""
    clean = _build(n_iter=60)
    noisy = _build('--arb-ref-noise-bps', '3', n_iter=60)
    for sim in (clean, noisy):
        sim.simulate(60, silent=True)
    assert clean.logger.fair_price_series == noisy.logger.fair_price_series
    assert (clean.amm_pools['hfmm'].x_history
            != noisy.amm_pools['hfmm'].x_history)


# ---- order book ladder ---------------------------------------------------

def _displayed(sim):
    arm = next(t for t in sim.traders if getattr(t, 'is_facility_arm', False))
    side = {name: [o for o in arm.orders if o.order_type == name and o.qty > 0]
            for name in ('bid', 'ask')}
    return arm, side


LADDER = ('--facility-arm', 'passive_book', '--arm-capital', '951999')


@pytest.mark.parametrize('share', [0.1, 0.5, 1.0])
def test_the_ladder_displays_the_declared_share_of_its_capital(share):
    sim = _build(*LADDER, '--arm-display-share', str(share))
    for _ in range(3):
        sim.simulate(40, silent=True)
        arm, side = _displayed(sim)
        base = sum(o.qty for o in side['ask'])
        quote = sum(o.qty * o.price for o in side['bid'])
        # Levels hold whole units, so up to one unit per level is lost.
        assert base <= share * arm.assets + 1e-6
        assert quote <= share * arm.cash + 1e-6
        assert base >= 0.9 * share * arm.assets - 20
        assert quote >= 0.9 * share * arm.cash - 20 * 100


def test_level_count_and_distance_apply_to_the_arm_alone():
    sim = _build(*LADDER, '--arm-display-share', '1', '--arm-levels', '7',
                 '--arm-level-step-ticks', '10')
    sim.simulate(1, silent=True)
    arm, side = _displayed(sim)
    prices = sorted({o.price for o in side['ask']})
    tick = sim.exchange._tick_size()
    assert len(prices) == 7
    gaps = [(b - a) / tick for a, b in zip(prices, prices[1:])]
    assert gaps == pytest.approx([10.0] * 6, abs=1.01)
    incumbents = [t for t in sim.traders if type(t).__name__ == 'MarketMaker'
                  and t is not arm]
    assert incumbents and all(
        (t.n_levels, t.level_step_ticks) == (20, 1.0) for t in incumbents)


def test_a_declared_displayed_quantity_is_shown_whatever_the_position():
    sim = _build('--facility-arm', 'dealer_of_last_resort',
                 '--arm-capital', '951999', '--arm-display-qty', '300')
    arm, _ = _displayed(sim)
    arm.assets -= 2_000
    arm.cash += 2_000 * 100.0
    sim.simulate(1, silent=True)
    _, side = _displayed(sim)
    assert sum(o.qty for o in side['ask']) == pytest.approx(300, abs=60)
    assert sum(o.qty for o in side['bid']) == pytest.approx(300, abs=60)


def test_a_share_and_a_quantity_cannot_both_be_declared():
    with pytest.raises(ValueError, match='arm-display'):
        _build(*LADDER, '--arm-display-share', '0.5', '--arm-display-qty', '9')


def test_a_fill_is_not_reposted_beyond_the_declared_share():
    sim = _build(*LADDER, '--arm-display-share', '0.5')
    sim.simulate(5, silent=True)
    arm, side = _displayed(sim)
    touch = side['ask'][0]
    arm._cancel_order(touch, reason='test')
    # The base behind the cancelled order is gone, as after a fill.
    arm.assets -= touch.qty
    arm.on_trade(0.0, touch.qty)
    _, side = _displayed(sim)
    assert sum(o.qty for o in side['ask']) <= 0.5 * arm.assets + 1


def test_a_run_with_a_variation_is_not_labelled_primary():
    parser = M.build_parser()
    assert M._primary_run_label(parser.parse_args([])) == 'primary'
    varied = parser.parse_args(['--arb-ref-delay', '3'])
    assert 'arb_ref_delay' in M._primary_run_label(varied)
