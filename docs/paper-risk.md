# Paper entry limits

The Paper dashboard reports remaining loss capacity, reserved stop risk, peak account value and current drawdown. A pause stops new account exposure. The existing position manager can still act on stops, targets and time limits. Research signals may still enter the separate shadow book. No broker orders are sent.

## Default policy

The defaults are engineering choices for the example $10,000 paper account. Local overrides in `config/risk.json` take precedence. These values have no demonstrated optimality.

| Rule | Default | Effect |
|---|---:|---|
| Maximum stop loss | $100 | Includes modeled trading and holding costs |
| Daily loss | $300 | Realized since midnight UTC with downside reserved for outstanding positions |
| Rolling loss | $600 | Same calculation over the last seven days |
| Peak drawdown | 8% | Use the highest starting balance, realized balance or complete equity observation |
| Horizon volatility | 1% | Limit notional times estimated volatility to 1% of budget, recheck against balance at fill |
| Correlated exposure | 50% | Cap proposed plus existing positively correlated or unknown exposure against balance |
| Correlation threshold | 0.75 | Account for long and short direction before comparing |
| Entry cost multiplier | 1.5 | Stress estimated execution, borrow and funding charges for selection |
| Gross / asset class / symbol | 90% / 90% / 20% | Cap open and pending positions |
| Position count / open risk | 5 / 4% | Also apply the 10% cash reserve |

The existing replay stage estimates horizon volatility from the sample standard deviation of the last 20 bar log returns times the square root of the replay horizon. This approximation can miss volatility jumps. Sizing takes the tightest applicable cap. No new market requests are made. Different timeframes, fewer than 30 common timestamped returns or missing profiles count toward the correlated limit. The estimate uses at most 60 returns saved at analysis time. It does not continuously update historical position profiles.

The selection check uses the larger of the stop and target prices to estimate exit friction. The fill check also deducts adverse entry drift from the original modeled edge. The stress multiplier changes admission only. Realized paper results still use the original saved cost assumptions. Zero configured funding or borrow means that charge is unmodeled.

Open and pending orders reserve stop risk. For newer complete marks, each position reserves the worse of its marked loss and stop risk. Newly added positions without an individual mark reserve planned risk until the next mark. Missing or stale portfolio marks with open positions can pause entries. An unresolved void in account history requires reconciliation. The peak persists across restarts and rolling loss resets. A flat account below the drawdown floor stays paused pending review. No automatic reset erases losses.

## Verification and limitations

Run `python3 -m pytest -q tests/test_entry_limits.py tests/test_paper.py tests/test_portfolio_feeds.py` with the project environment. The policy version is `paper-risk-v3`. Older outcomes remain in account history and are excluded from new policy-specific setup evidence.

These are simulated entry constraints. Gaps, delayed prices, missed marks and changing correlations can produce larger losses. They do not establish profitable performance. The local paper ledger assumes a single writer per desk.
