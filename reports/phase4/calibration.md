# Can traders trust the confidence score?

**Keep the filters in research.** Calibration reduced probability error relative to the raw model. Neither market beat a forecast that simply repeated the earlier frequency of up moves. Raising the threshold to 60% removed every calibrated call. That leaves no accuracy estimate.

| Four-hour forecasts | Raw Brier | Calibrated Brier | Earlier up rate Brier | Calibrated directional accuracy | Accuracy at ≥55% |
|---|---:|---:|---:|---:|---:|
| BTC/USDT | 0.253109 | 0.250252 | 0.250251 | 51.39% | 57/110 (51.82%) |
| ETH/USDT | 0.254987 | 0.250560 | 0.249968 | 50.02% | 27/64 (42.19%) |

Brier is mean squared error for the probability of a higher next close. Lower is better. The BTC difference from the simple baseline is negligible. Among raw calls with at least 60% confidence, BTC averaged 62.95% confidence and 49.68% correct across 314 calls. ETH averaged 63.24% confidence and 52.80% correct across 375. A high score alone did not justify taking a position.

## Historical protocol

Run `python3 scripts/calibration_trial.py` with the original Phase 4 histories. The script verifies both input hashes and uses BTC as context for ETH. The walk-forward model refits every 150 bars with up to 4,000 training rows. Logistic regression and LightGBM were available for this run. A separate logistic calibration fit used 5,488 earlier out-of-sample forecasts per market, skipped one boundary row and stayed fixed during scoring. The base model continued retraining on earlier observations.

The reused historical window starts September 21, 2025 UTC. Each market supplied 2,699 scored forecasts through December 14, 2026. The last candle has no next close. Confidence is the larger of the up and non-up probabilities. Filters exclude exact 50% ties. A flat close counts as non-up. No execution, costs or P&L were simulated. Thresholds are descriptive and have no authority over orders. See [full results](calibration.json).

## Forward check

Run `python3 scripts/calibration_forward.py` to read the local journal without writing to it. At implementation there were zero paired observations. The existing 150 ML records included just one timely forecast, for a different interval.

New analyses of BTC and ETH on 4h with horizon 1 can capture paired raw and desk-calibrated forecasts. The desk refits calibration on resolved history, so this measures the running application separately from the frozen experiment. Only forecasts recorded within five minutes of the input close and before the target close qualify. Missing exact target bars are excluded. The first saved ML forecast per symbol, interval and input bar wins, so another horizon may preempt collection. This depends on analyses running and the journal resolving outcomes. It provides no continuous coverage guarantee or independent timestamp verification.
