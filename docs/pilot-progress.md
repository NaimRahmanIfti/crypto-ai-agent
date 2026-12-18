# Pilot progress • 15 December 2026

**Decision — internal testing only.** The public preflight blocks release without evidence of source permissions, legal review and deployment controls. No live orders, customer invitations or cloud resources are required for this phase.

## Part 1 • Private paper workspaces

The server now uses an opaque workspace key assigned by its authentication database. Requests cannot select another ledger by supplying a user ID. Each desk has its own SQLite paper database, notes, agent output, alerts, ticket files, discipline log and schedule. Login sessions for the same user share that desk. Background scans skip disabled accounts on subsequent passes. Phase 2 adds permission checks during scans. See the worker limitations below.

The previous shared ledger has no trustworthy user ownership. It stays in its original location. The private accounts start empty. Preserve the old files for offline review. Existing simulated positions in the legacy ledger will no longer be monitored. Back up auth and workspace data as one consistent snapshot with the service stopped. No automatic import or deletion has been implemented.

The application remains a single-process pilot with per-account files. Global market forecasts, research reports, risk configuration, feed data and the prediction journal are shared. Avoid storing personal notes in these shared datasets. Production requires a database and worker design with enforced ownership across processes.

## Verification

| Area | Local check | Release limitation |
|---|---|---|
| Account separation | Two authenticated users, a pending order, a forged user ID, a private thesis, independent settings, workspace reopening and account disablement | Add multi-process isolation, cancellation and backup restore drills |
| Scheduling | New accounts default off. Only opted-in desk starts a simulated scan in the test | Workers require explicit server enablement. Monitor worker delay under load |
| Shared calculations | 50 concurrent handler requests across two accounts use one mocked crypto calculation. Changing asset class starts another | Synthetic test covers request sharing only. No latency or live capacity claim |
| Dashboard | [Chrome results](../reports/pilot/browser/browser.json) cover navigation, synthetic charts, settings and mobile width | Verify real feed outages, accessibility and more devices |
| Economics | [Cost report](../reports/cost-sensitivity.md) holds historical fills fixed | No new strategy performance established |
| Release gate | [Offline preflight](pilot-preflight.md) checks supplied review metadata and deployment flags | Review attestations require independent verification. This CLI is not connected to a deployment pipeline |

## Part 2 • Recovery and scheduled scans

- [Offline backup and restore](workspace-backup.md) passed a synthetic round trip with a pending order, thesis, fresh sign-in, revoked session, revoked invite and automatic entries disabled.
- [PostgreSQL snapshot import](postgres-migration.md) passed isolation, idempotency and rollback checks on a disposable PostgreSQL 16.2 database. The server continues using SQLite. Before production, implement a PostgreSQL runtime adapter, least-privilege roles and a rehearsed cutover with rollback.
- [Paper workers](paper-workers.md) persist scheduled entry jobs, reject duplicate claims and pause ambiguous interrupted scans. [Browser checks](../reports/phase2/browser/browser.json) cover acknowledgement with synthetic data.

## Part 3 • Feed reliability

[Provider and replay notes](market-data-reliability.md) separate observed live access from synthetic outages and in-process throughput. [Chrome checks](../reports/phase3/browser/browser.json) cover mobile feed failure and an expired signal returning to WAIT before automatic refresh. Stock streaming still requires an entitled account.

## Part 4 • Historical comparison and timing safeguards

[BTC and ETH comparison](../reports/phase4/README.md) uses frozen 4h histories. Both variants lost money after costs. Neither is eligible for promotion. This trial does not use the directional model. The model's training purge and cache identity were corrected separately. Historical ML backtests still use raw move-weighted scores while the current estimate can be calibrated. The existing significance tests use approximate sample sizes. Resolve these limitations before relying on the ML confidence gate.

The forward ledger now bounds decision and observation times, excludes historical timing violations and blocks coverage for overdue outcomes. Source times remain caller-reported. No forward performance claim or automatic model promotion is authorized.

## Historical regime check

The [regime experiment](../reports/phase4/regimes.md) lost money on both markets and missed the equal-exposure random median. Keep it offline. Prospective validation remains open.

## Remaining sequence

1. Verify the [private export controls](production-security.md) and [worker timings](pilot-performance.md) against the real TLS proxy and production-sized histories. Rehearse the full cutover and restore on isolated infrastructure before moving customer data.
2. Freeze a matched-exposure prospective comparison. Add independently timestamped first-eligible observations and data-source revision history. Measure execution lag, coverage and net returns across regimes.
3. Document permissions for each feed, review the product with counsel and test the daily research workflow with invited volunteers only after readiness checks pass.
4. Pilot on isolated infrastructure with measured response times and costs. Keep brokerage execution out of the pilot.

See the [full product plan](product-launch.md) for the remaining commercial milestones and research criteria.
