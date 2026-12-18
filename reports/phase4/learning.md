# Controlled learning for four-hour crypto forecasts

**Decision — keep the current desk weights.** On 100 later observations per symbol, the proposals produced one fewer directional call per market and the same total number of correct calls. These are forecasts. The experiment measures neither execution nor profitability.

| Market | Proposed reduction | Current correct / called | Proposed correct / called | Mean squared error before → after |
|---|---|---:|---:|---:|
| BTC/USDT | Trend 10% | 41/81 (50.62%) | 41/80 (51.25%) | 1.1512 → 1.1456 |
| ETH/USDT | Trend and structure 10% each | 33/71 (46.48%) | 33/70 (47.14%) | 1.1575 → 1.1526 |

BTC skipped one right call and one wrong call and made one new right call. ETH skipped one wrong call. Neither reversed direction. This is too little evidence to promote a change.

## Historical replay

Run `python3 scripts/learning_trial.py` against the original cached Phase 4 snapshots to regenerate [the machine-readable results](learning.json). The script checks the input hashes, then computes technical factors using history through each decision. It supplies no historical news, macro, crypto sentiment or benchmark feed. The experiment reuses the exploratory period and cannot validate the full desk or guarantee independent outcomes.

Each series starts at zero-based bar 4100. Decisions are 11 bars apart and predict the sign of the ten-bar close-to-close log return. This leaves a gap between forecasts. The first 200 decisions train the proposal. The next 100 begin at bar 6300. Squared error compares the continuous swing score to −1, 0 or +1 across all decisions. Directional accuracy counts only scores above 0.12 or at or below −0.12, following the desk verdict thresholds.

## Learning policy

For each technical input, simulate reducing its raw weight by 10% and renormalizing the blend. Require at least 40 scores above 0.15 in absolute magnitude in each 100-row training half. Require lower error in both halves. Select at most two inputs by their weaker improvement. Keep risk and contextual weights unchanged. The training rows and proposal determine the fingerprint. Later observations cannot tune the proposal. Higher or equal test error rejects it. Lower error only permits more research. No promotion path exists.

## Forward monitor

Open Track record on a four-hour crypto analysis. The monitor uses the local journal, separately per symbol, independently of the historical replay and the track-record date toggle. It needs analyses within five minutes of close, a matching desk score, and an exact target candle. It records when the outcome became available and excludes late backfills. Testing begins only after all training results were available. Stock sessions and other intervals are outside this policy. Demo data never contributes.

At perfect coverage the 300 observations take roughly 550 days. Gaps extend this. The desk does not guarantee continuous collection. The monitor reconstructs one trial from the versioned SQLite observations on each review. Changing the model or selection policy needs a new version and a fresh trial. This is local evidence without independent timestamp verification.
