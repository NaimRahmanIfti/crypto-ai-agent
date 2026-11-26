"""Net trade statistics. Never annualise a sequence of overlapping trades as daily returns."""
from collections import Counter, defaultdict

import numpy as np


def trade_metrics(rows, capital=10_000.0):
    closed = sorted((r for r in rows if r.get('status') == 'CLOSED' and r.get('pnl') is not None),
                    key=lambda r: r['closed'])
    pnl = np.array([r['pnl'] for r in closed], dtype=float)
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    balance, peak, dd, dd_cash = capital, capital, 0.0, 0.0
    for p in pnl:
        balance += p
        peak = max(peak, balance)
        dd_cash = max(dd_cash, peak - balance)
        dd = max(dd, (peak - balance) / peak) if peak > 0 else dd
    return {
        'n': len(closed), 'win_rate': float((pnl > 0).mean()) if len(pnl) else None,
        'average_win': float(wins.mean()) if len(wins) else None,
        'average_loss': float(losses.mean()) if len(losses) else None,
        'profit_factor': float(wins.sum() / -losses.sum()) if len(losses) else None,
        'expectancy': float(pnl.mean()) if len(pnl) else None,
        'pnl': round(float(pnl.sum()), 2),
        'cost': round(sum(r.get('cost') or 0 for r in closed), 2),
        'gross_pnl': round(float(pnl.sum()) + sum(r.get('cost') or 0 for r in closed), 2),
        'realized_max_drawdown': dd, 'realized_drawdown_dollars': round(dd_cash, 2),
        'sharpe': None,
        'sharpe_note': 'Unavailable: a regular portfolio mark-to-market equity series was not recorded.',
        'statuses': dict(Counter(r.get('status', 'UNKNOWN') for r in rows)),
    }


def paper_report(rows, capital=10_000.0):
    """Keep account and unconstrained shadow book separate in every grouping."""
    books, groups = {}, []
    for book in sorted({r['book'] for r in rows}):
        subset = [r for r in rows if r['book'] == book]
        books[book] = trade_metrics(subset, capital)
        if book != 'account':
            books[book]['realized_max_drawdown'] = None
        for field in ('asset', 'symbol', 'timeframe', 'regime', 'setup', 'side', 'policy_version'):
            bins = defaultdict(list)
            for r in subset:
                value = r.get('plan', {}).get(field, 'unknown') if field in ('regime', 'policy_version') else r.get(field, 'unknown')
                bins[str(value)].append(r)
            groups.extend({'book': book, 'dimension': field, 'value': value, **trade_metrics(g, capital)}
                          for value, g in sorted(bins.items()))
    for group in groups:
        group['realized_max_drawdown'] = None  # no separately allocated capital per subgroup
    return {'books': books, 'groups': groups,
            'limitations': ['Closed-trade P&L after modeled costs; not a broker reconciliation.',
                           'Drawdown is realized-only; open-position risk is omitted.',
                           'Shadow trades have no shared capital constraint: their sum is not a portfolio return.',
                           'Legacy regime and policy version remain unknown; never inferred using later data.',
                           'Missing-data VOID trades remain visible and are excluded from P&L, creating coverage risk.',
                           'Costs are configured scenarios, not observed rates; legacy holding costs, dividends and queue position are unmodelled.']}


def equity_metrics(marks, interval=60, min_returns=30, min_span_days=7):
    """Only an uninterrupted, fully covered, constant-capital regular series qualifies.

    Annualization uses calendar time (365 days), zero risk-free rate; this is a
    descriptive paper statistic, not evidence of predictive skill.
    """
    out = {'sharpe': None, 'max_drawdown': None, 'drawdown_dollars': None,
           'samples': len(marks), 'eligible': False,
           'note': 'Insufficient regular, fully covered portfolio marks.',
           'annualization': '365 calendar days; zero risk-free rate; sample standard deviation'}
    if len(marks) < 2:
        return out
    if any(not m.get('complete') or m.get('equity') is None for m in marks):
        out['note'] = 'Missing/stale position coverage or unresolved VOID history in equity marks.'
        return out
    if len({m.get('capital') for m in marks}) != 1:
        out['note'] = 'Capital changed; cash-flow-adjusted returns are not available.'
        return out
    ts = np.array([m['t'] for m in marks], dtype=float)
    delta = np.diff(ts)
    if interval <= 0 or np.any(np.abs(delta - interval) > interval * .2):
        out['note'] = 'Irregular mark spacing or an outage; no interpolation or gap filling.'
        return out
    values = np.array([m['equity'] for m in marks], dtype=float)
    if not np.isfinite(values).all() or np.any(values <= 0):
        out['note'] = 'Nonpositive or invalid equity prevents return statistics.'
        return out
    peak = np.maximum.accumulate(values)
    out.update(max_drawdown=float(np.max(1 - values / peak)),
               drawdown_dollars=round(float(np.max(peak - values)), 2),
               span_days=float((ts[-1] - ts[0]) / 86400))
    returns = np.diff(values) / values[:-1]
    if len(returns) < max(2, min_returns) or out['span_days'] < min_span_days:
        return out
    sd = returns.std(ddof=1)
    if sd <= 0:
        out['note'] = 'Zero return variance; Sharpe is undefined.'
        return out
    out.update(sharpe=float(returns.mean() / sd * np.sqrt(365 * 86400 / interval)),
               eligible=True, note='Descriptive statistics over observed regular marks only; not a validated edge.')
    return out
