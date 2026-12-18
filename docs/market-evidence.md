# Market evidence

LiquidityVolumeAgent and NewsEvidenceAgent serve research context through /api/analyze. The chart evidence control shows the prior range and, for a qualifying event, the sweep marker and event extreme. The range boundary is a separate early failure level. These annotations do not change orders or sizing.

The latest closed candle must breach and reclaim a boundary of the preceding 20 closed bars. Volume is compared with those same 20 bars. The 1.5× threshold is unvalidated. Both-edge sweeps and invalid or missing required inputs produce WAIT. Candle data cannot identify actual stop executions, aggressor side or available depth. The mean ignores time-of-day patterns.

## December 15 synthetic reviews

| Review | Checks passed with skill | Without skill |
|---|---:|---:|
| [Liquidity](../skills/liquidity-sweep/SKILL.md) | 16/20 | 15/20 |
| [Volume](../skills/volume-check/SKILL.md) | 18/21 | 15/21 |

Counts pool assertions. The generated benchmark instead averages three case percentages per condition. Implementation checks are separate. One agent handled each set of three prompts for each condition. The same reviewer graded all answers once, without blinding. No timing or token telemetry was available. All six case pairs agreed on the basic review or wait decision. Neither strategy accuracy nor profitability was measured.

Compound limitations were often incomplete. The assisted weak-volume answer described the rejection boundary but omitted the event high as the formal invalidation level. Two unassisted volume answers misstated the range high. The latter issue fell outside the initial rubric. Each iteration folder includes the evaluated skill text. Subsequent wording clarifies these points and awaits fresh unseen cases.

## Evidence and boundaries

- [Isolated browser results](../reports/market-evidence/browser/browser.json) and [synthetic chart](../reports/market-evidence/browser/sweep-annotations.png). Synthetic fixtures exercise rendering and navigation only.
- [Public product plan](product-launch.md) covers source permissions, user isolation and forward evaluation.
