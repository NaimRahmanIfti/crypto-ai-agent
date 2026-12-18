"""Run with python -B scripts/feed_replay.py. Only the benchmark timing varies."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from threading import Barrier
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from engine import feeds

BASE = datetime(2026, 6, 16, 14, 30, tzinfo=timezone.utc).timestamp()
BTC = ("crypto", "BTC")
AAPL = ("stock", "AAPL")
CLIENTS = 50


def utc(ts):
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="milliseconds")


def replay(hub, clock):
    trace = []
    hub.state("coinbase-stream", connected=True, last_message=BASE)
    hub.state("alpaca-iex", connected=True, last_message=BASE)

    def step(ms, label, key, handler, payload, expected, **options):
        clock[0] = BASE + ms / 1000
        handler(payload)
        quote = hub.quote(*key, **options)
        price = round(quote["price"], 6) if quote else None
        if price != expected:
            raise AssertionError(f"{label}: expected {expected}, got {price}")
        source = "coinbase-stream" if key == BTC else "alpaca-iex"
        state = hub.status()["sources"][source]
        trace.append(dict(connected=state["connected"], source_stale=state["stale"],
                          received=utc(clock[0]), scenario=label, symbol=key[1],
                          input=payload, options=options, visible_price=price,
                          visible_event=utc(quote["event_ts"]) if quote else None))

    def ticker(ms, label, trade, price, expected, lag=40):
        event = dict(type="ticker", product_id="BTC-USD", trade_id=trade,
                     time=utc(BASE + (ms-lag)/1000), price=f"{price:.2f}",
                     best_bid=f"{price-.01:.2f}", best_ask=f"{price+.01:.2f}",
                     volume_24h="18764.52")
        step(ms, label, BTC, hub.coinbase, event, expected)

    def stock(ms, label, mid, expected, lag=25):
        event = dict(T="q", S="AAPL", bp=round(mid-.01, 2), ap=round(mid+.01, 2),
                     bs=4, **{"as": 2}, bx="V", ax="V", t=utc(BASE + (ms-lag)/1000))
        step(ms, label, AAPL, hub.alpaca, event, expected)

    ticker(100, "initial_trade", 840001, 68420.10, 68420.10)
    stock(150, "initial_midpoint", 212.50, 212.50)
    ticker(500, "trade_gap", 840003, 68421.20, None)
    ticker(600, "gap_persists", 840004, 68421.50, None)
    for ms, label, source, at, expected in [
        (700, "wrong_venue", "binance", .65, None),
        (800, "old_snapshot", "coinbase", .42, None),
        (900, "quote_recovered", "coinbase", .85, 68421.50),
    ]:
        step(ms, label, BTC, lambda q: hub.reconciled(*BTC, q),
             dict(source=source, event_ts=BASE+at, price=68421.50), expected)
    ticker(950, "late_trade", 840002, 68420.75, 68421.50, lag=650)
    stock(1200, "new_midpoint", 212.75, 212.75)
    stock(1300, "late_quote", 212.30, 212.75, lag=500)
    step(1500, "disconnect", AAPL, lambda state: hub.state("alpaca-iex", **state),
         {"connected": False}, None)
    clock[0] = BASE + 2
    hub.state("alpaca-iex", connected=True, last_message=clock[0])
    stock(2300, "reconnected_quote", 212.80, 212.80)
    step(17000, "expired_quote", BTC, hub.coinbase,
         dict(type="heartbeat", product_id="BTC-USD", time=utc(BASE+16.98),
              last_trade_id=840004), None)
    # Relax quote TTL to isolate the source's 30-second silence check.
    step(33500, "silent_source", AAPL, lambda _: None, {}, None, max_age=60)
    stock(34000, "stock_resumed", 212.90, 212.90)
    ticker(34100, "crypto_resumed", 840005, 68422.25, 68422.25)
    counts = dict(hub.db().execute("SELECT kind, COUNT(*) FROM events GROUP BY kind"))
    if counts.get("gap") != 1 or counts.get("rest_reconciliation") != 1:
        raise AssertionError(counts)
    return {"trace": trace, "journal_counts": counts}


def benchmark(hub, rounds=1000):
    started = []
    gate = Barrier(CLIENTS, action=lambda: started.append(perf_counter_ns()), timeout=15)

    def client(index):
        samples = []
        errors = 0
        keys = ((BTC, 68422.25), (AAPL, 212.90))
        gate.wait()
        for i in range(rounds):
            key, expected = keys[(index+i) % 2]
            before = perf_counter_ns()
            quote = hub.quote(*key)
            samples.append(perf_counter_ns()-before)
            if not quote or round(quote["price"], 6) != expected:
                errors += 1
        return samples, errors, perf_counter_ns()

    with ThreadPoolExecutor(max_workers=CLIENTS) as pool:
        results = list(pool.map(client, range(CLIENTS)))
    elapsed = (max(end for _, _, end in results)-started[0])/1e9
    samples = sorted(t for batch, _, _ in results for t in batch)
    errors = sum(n for _, n, _ in results)
    if errors:
        raise AssertionError(f"{errors} missing or incorrect shared reads")
    return dict(clients=CLIENTS, reads_per_client=rounds, reads=len(samples),
                incorrect_reads=errors, elapsed_seconds=round(elapsed, 6),
                reads_per_second=round(len(samples)/elapsed),
                latency_us={f"p{p}": samples[(len(samples)*p+99)//100-1]/1000
                            for p in (50, 95, 99)})


def run(rounds=1000):
    clock = [BASE]
    hub = feeds.FeedHub(":memory:", clock=lambda: clock[0])
    # Pin the adapter's feed selection without modifying the process environment.
    with closing(hub.db()):
        with patch.object(feeds, "os", SimpleNamespace(environ={"ALPACA_DATA_FEED": "iex"})):
            result = replay(hub, clock)
        metrics = benchmark(hub, rounds)
    return {"mode": "offline synthetic", "replay": result, "benchmark": metrics,
            "limitations": [
                "Synthetic adapter messages and simulated connection flags only. No socket lifecycle, network or live REST calls.",
                "Reconciliation restores quote eligibility only. The journal samples quotes and cannot reconstruct missing trades or bars.",
                "50 barrier-synchronized Python threads share one frozen two-symbol cache. No concurrent writes, HTTP, browsers or multi-process load.",
                "Latency measures quote calls. Throughput includes scheduling and validation after the barrier. Timing varies with host load and the GIL."
            ]}


if __name__ == "__main__":
    report = run()
    output = ROOT / "reports/phase3/replay.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["benchmark"]))
