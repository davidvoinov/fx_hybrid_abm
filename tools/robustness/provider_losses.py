"""What the providers of a pool lost, and to whom.

The published measurement reports one loss per window, the value given up to
everyone who traded against the pool. Two parties do so, the customers and the
arbitrage that aligns the pool with the reference price, and the pool books the
reserves each of them moved. Valued at the reference price of the period, the
two columns add up to the published loss exactly, because the loss is linear in
the reserves that changed hands.

The same records split the change in reserve value into trading, arbitrage,
withdrawals and the repricing of what the pool held.
"""
import numpy as np

from AgentBasedModel.venues.amm import TRADE_SOURCES
from tools.robustness.lp_pnl_corrected import _series


def losses_by_source(pool, price, shock, window):
    """Loss, fees and reserve change over a window, in quote currency.

    ``loss`` and ``fees`` carry one entry per party, and their sums are the
    loss and fees of ``lp_pnl_corrected.components``. ``unattributed`` is the
    part of the loss no booked trade explains, which is zero unless something
    outside the venue has written to the reserves.

    ``reserve_change`` runs from the last price before the window to the last
    price in it and sums to the change in the value of the reserves.

    ``None`` when the window does not fit in the run or the pool was empty
    when it opened.
    """
    x, y, fb, fq, dx, dy, n = _series(pool, price)
    first, last = shock + window[0], shock + window[1]
    if first < 0 or last > n:
        return None
    steps = slice(first, last)
    p = np.asarray(price, dtype=float)[steps]
    before = float(price[first - 1]) if first > 0 else float(price[0])
    opening = x[first] * p[0] + y[first]
    if opening <= 1e-9:
        return None

    loss, fees = {}, {}
    for source in TRADE_SOURCES:
        record = {key: np.asarray(values, dtype=float)[steps]
                  for key, values in pool.source_history[source].items()}
        loss[source] = float(-(record['dx'] * p + record['dy']).sum())
        fees[source] = float((record['fee_base'] * p
                              + record['fee_quote']).sum())
    withdrawals = float((dx[steps] * p + dy[steps]).sum())
    moved = float((np.diff(x[first:last + 1]) * p
                   + np.diff(y[first:last + 1])).sum())
    loss['unattributed'] = withdrawals - moved - sum(loss.values())
    repricing = float((x[steps] * np.diff(np.concatenate(([before], p)))).sum())
    return {
        'opening_value': float(opening),
        'loss': loss,
        'fees': fees,
        'reserve_change': {
            'trading': -loss['customer'],
            'arbitrage': -loss['arbitrage'],
            'unattributed': -loss['unattributed'],
            'withdrawals': withdrawals,
            'repricing': repricing,
        },
    }
