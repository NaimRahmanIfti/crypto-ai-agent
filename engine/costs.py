"""Explicit scenario costs, not observed execution/borrow/funding rates.

Spread is the full bid/ask width: half is charged on each side. Fill prices remain
reference prices; all friction is deducted once as cash costs. Holding charges
use entry notional and elapsed calendar time (simple, no compounding).
"""
import math

DEFAULT_COSTS = {
    'crypto': {'fee_bps': 10.0, 'spread_bps': 4.0, 'slippage_bps': 3.0,
               'borrow_apr_pct': 0.0, 'funding_bps_per_day': 0.0},
    'stock': {'fee_bps': 0.0, 'spread_bps': 4.0, 'slippage_bps': 3.0,
              'borrow_apr_pct': 0.0, 'funding_bps_per_day': 0.0},
}


def assumptions(asset, rules=None, plan=None):
    if plan and plan.get('cost_assumptions'):
        return dict(plan['cost_assumptions'])
    if plan is not None:  # Preserve pre-migration open trades' original model.
        rate = plan.get('cost_per_side', .0015 if asset == 'crypto' else .0005)
        return {'fee_bps': float(rate) * 10000, 'spread_bps': 0.0, 'slippage_bps': 0.0,
                'borrow_apr_pct': 0.0, 'funding_bps_per_day': 0.0,
                'source': 'legacy aggregate scenario; holding costs unmodelled'}
    out = {**DEFAULT_COSTS[asset], **(rules or {}).get('paper_costs', {}).get(asset, {})}
    for key in DEFAULT_COSTS[asset]:
        value = float(out[key])
        if not math.isfinite(value) or value < 0:
            raise ValueError(f'Invalid paper cost assumption: {key}')
        out[key] = value
    out['source'] = 'configured scenario, not observed rates; zero holding rates mean unmodelled'
    return out


def side_rate(model):
    return (model['fee_bps'] + model['spread_bps'] / 2 + model['slippage_bps']) / 10000


def holding_cost(model, notional, side, seconds):
    days = max(0.0, seconds) / 86400
    borrow = notional * model['borrow_apr_pct'] / 100 * days / 365 if side == 'SHORT' else 0.0
    # Deliberately a nonnegative stress charge on either side, not signed perpetual funding.
    funding = notional * model['funding_bps_per_day'] / 10000 * days
    return borrow + funding


def trade_cost(t, price, at, price_b=None):
    model = assumptions(t['asset'], plan=t.get('plan', {}))
    seconds = max(0, at - (t.get('opened') or at))
    execution = side_rate(model) * t['qty'] * (t['fill'] + price)
    holding = holding_cost(model, t['qty'] * t['fill'],
                           'LONG' if t['setup'] == 'pair_spread' else t['side'], seconds)
    if t['setup'] == 'pair_spread':
        execution += side_rate(model) * t['qty_short'] * (t['fill_b'] + price_b)
        holding += holding_cost(model, t['qty_short'] * t['fill_b'], 'SHORT', seconds)
    return {'execution': execution, 'holding': holding, 'total': execution + holding}


def signal_horizon(signal):
    from .agents.risk import HORIZON
    from .data import INTERVAL_SECONDS
    if signal.timeframe == '1d':
        return (10 if signal.asset == 'crypto' else 14) * 86400
    return HORIZON.get(signal.timeframe, 6) * INTERVAL_SECONDS.get(signal.timeframe, 3600)


def signal_unit_risk(signal, price=None, rules=None):
    from .agents.config import load
    entry = signal.get('entry') if price is None else price
    stop = signal.get('stop')
    model = signal.context.get('cost_assumptions') or assumptions(signal.asset, rules or load())
    return (abs(entry-stop) + side_rate(model)*(entry+stop)
            + holding_cost(model, entry, signal.side, signal_horizon(signal)))


def entry_cost_r(model, entry, stop, target, side, seconds, multiplier):
    """Stress both sides and holding charges against the original price-risk unit."""
    distance = abs(entry - stop)
    if not distance or not math.isfinite(multiplier) or multiplier < 1:
        raise ValueError('Invalid price risk or entry cost multiplier')
    execution = side_rate(model) * (entry + max(stop, target))
    return multiplier * (execution + holding_cost(model, entry, side, seconds)) / distance
