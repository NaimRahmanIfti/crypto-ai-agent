# Scheduled paper scans

Keep one server process per state directory. SQLite serializes job claims across connections. Other agent files, desktop sessions and position management still require the single-process pilot. No live orders are supported.

## Operating modes

- The server defaults to paused. For isolated testing use `QUANT_DEMO=1 QUANT_PAPER_AUTOSTART=1 python3 server.py` with a separate state directory and matching demo authentication database. Each user also has to enable automatic entries. Existing position checks and equity marks run independently of the auto-entry preference when the server scheduler is enabled.
- A producer queues opted-in accounts once a minute. One worker processes each account's stock and crypto scan sequentially. Last full scan times persist separately for each market. Crypto is eligible continuously and the stock scan checks market hours.
- Automatic scans use account authorization and the auto preference independently of browser login. Manual desk runs require the initiating session. Checks happen at stage boundaries and immediately before saving a new simulated trade. They cannot interrupt a network call in progress, undo completed writes or guarantee atomic cancellation across databases.
- Only entry scans use the queue. Monitoring, position updates, manual requests and alerts are separate. Heavy scans can delay other users. Measure queue lag and stale jobs before increasing pilot size.

## After a crash

The queue lives in the active state root as scheduler.db. A unique account and UTC minute prevent repeated scheduling in the same slot. A 15-second lease may be reclaimed before work starts. Jobs that have waited two minutes from the start of their minute are skipped. A running job has a 15-minute limit. On expiry the next claim moves it to review. Do not delete scheduler.db to clear a pause.

The dashboard shows the latest job under Demo trades. A failed or expired dispatched scan may already have saved trades. Review both books, pending orders and the last scan time. Acknowledge only after reconciliation. Only the signed-in owner can release their own blocked slot. Acknowledging permits future scheduled entries and never repeats that slot. The worker keeps seven days of ordinary completed, stale and cancelled slots. Review history is retained.

A restore intentionally excludes the queue, clears old sessions and disables automatic entries. Inspect recovered positions before enabling either the scheduler or automatic entries. Recheck permissions and account changes since the snapshot.
