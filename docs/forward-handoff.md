# Move the registered forward collector

Keep one writer across both hosts. The OS lock protects only processes sharing
the same lock file. Designate one operator, record the active host and freeze
other starts, scheduled jobs and automatic redeploys during the move. If the
old host is unreachable, fence it before enabling a replacement. Never register
again, merge histories or backfill missed observations.

Use Python 3.12, synchronized clocks and identical frozen collector code.
Prepare the Linux image and test access before stopping collection. Schedule
outside entry and exit windows. Pending pairs retain their original deadlines.
A late exit can be excluded.

## Final export on macOS

From the repository root, confirm the launch agent uses the default state
directory. For a custom worker use its exact forward directory instead.
**Stop local collection before the final export.** Remove the scheduled agent,
stop any manual watch process and verify the job is absent and no collector
process remains. A free lock between scheduled runs alone proves nothing.

```sh
.venv/bin/python scripts/forward_service.py remove
.venv/bin/python scripts/forward_service.py status
pgrep -fl collect_forward.py
```

Expect the job to be absent and no process matches. Investigate any other
error. Keep local disabled through transfer, verification and remote operation.

```sh
umask 077
export QUANT_DEMO=0 QUANT_FORWARD_DIR="$PWD/state"
out=$(mktemp -d)
.venv/bin/python scripts/forward_handoff.py export "$out/ledger.db"
```

Record the printed SHA-256 and counts independently. Export holds the worker
lock, reads one SQLite transaction and rebuilds only the three ledger tables
in a private file. It rejects unexpected schema, incompatible registrations,
invalid hashes and incomplete pairs. No user workspace, free pages, health
file, secrets or SQLite sidecars are needed. Use trusted collector-generated
records only. Checksums cannot establish provenance or detect an earlier
valid history substituted before export. Compare counts against prior records.

Set SHA to the recorded digest. Transfer only the snapshot over authenticated
SSH to a new private staging directory on the Linux host.

```sh
.venv/bin/python scripts/forward_handoff.py verify "$out/ledger.db" --sha256 "$SHA"
ssh "$HOST" 'umask 077 && mkdir "$HOME/forward-in"'
scp -p "$out/ledger.db" "$HOST:forward-in/ledger.db"
```

## Linux Docker Compose

Use the intended Compose project throughout. Confirm the collector is stopped
and no other process uses its forward volume. Use a fresh empty forward
volume. Restore refuses existing contents except the lock. Preserve old
volumes separately. Never clear a volume to bypass a refusal.

Run from the matching checkout with SHA set from the independent record.
These commands assume standard Linux Docker UID mapping. The image build
includes the handoff script. The collector service
mounts only the project forward volume. The temporary transfer directory
must be accessible to UID 10001 and remain private.

```sh
set -eu
: "${SHA:?set the trusted export digest}"
docker compose --profile forward stop collector
stage=$(sudo mktemp -d /var/tmp/forward.XXXXXXXX)
sudo install -o 10001 -g 10001 -m 600 "$HOME/forward-in/ledger.db" "$stage/ledger.db"
sudo chown 10001:10001 "$stage"
handoff() {
  docker compose --profile forward run --rm --no-deps -T \
    -v "$stage:/transfer:ro" collector python scripts/forward_handoff.py "$@"
}
handoff verify /transfer/ledger.db --sha256 "$SHA"
handoff restore /transfer/ledger.db --sha256 "$SHA"
handoff verify /forward/validation.db --sha256 "$SHA"
docker compose --profile forward run --rm --no-deps -T collector python scripts/collect_forward.py --check
```

Restore locks the destination, checks the staged bytes, publishes without
overwrite, reopens the installed copy and runs worker preflight. Compare all
reports with the original. Stop on any failure or discrepancy. For a retry
use a fresh destination. Keep transfer files protected and remove temporary
copies after acceptance according to retention policy.

Only after confirming the source remains stopped, start one collector.

```sh
docker compose --profile forward up -d --no-deps collector
docker compose --profile forward exec -T collector python scripts/collect_forward.py --health
```

## Monitor and roll back

Run the exec health command every 30 seconds from an independent supervisor.
Allow up to 120 seconds for the first successful cycle. Alert on nonzero exit,
timeout, missing container, missing or invalid heartbeat, collection error,
blocked status or heartbeat age over 120 seconds. Also alert externally if
successful probes stop arriving for 120 seconds, including host or monitor
failure. A stopped container cannot report its own failure. Check BTC and ETH
and track missed windows. Never automatically start a second writer.

* Before any remote writer start, confirm Linux is stopped and fenced. Check
  the untouched local ledger with `.venv/bin/python scripts/collect_forward.py --check`
  and reinstall the original agent with `.venv/bin/python scripts/forward_service.py install`.
* After any possible remote writes, stop Linux with
  `docker compose --profile forward stop collector`, disable restarts and
  verify no writer remains. Keep local stopped. Export the latest volume with
  the same one-off collector command, mounting a new empty UID 10001 mode
  0700 transfer directory **writable** and running
  `python scripts/forward_handoff.py export /transfer/latest.db`.
  Transfer privately in reverse, preserving mode 0600 and setting local
  ownership. Verify against the new digest. Set QUANT_FORWARD_DIR to a new
  private empty local directory, restore and verify its validation.db as
  above. Run `scripts/collect_forward.py --check` then `--watch` with that
  same environment and the local virtualenv. Monitor with the same directory.
  The default launch agent uses state, so leave it removed. Preserve the
  old state and remote volume for investigation. If the latest history cannot
  be verified, keep both stopped.

## Local recovery drill

On the development Mac with the isolated quant-pilot Colima profile running
and the registered BTC/ETH trial between deadlines, use

```sh
DOCKER_CONTEXT=colima-quant-pilot docker-buildx build --load -t quant-pilot:selection .
.venv/bin/python scripts/forward_drill.py
```

The script backs up the default ledger read-only, rebuilds the transfer
snapshot in a temporary directory and streams it into a disposable offline
container. It checks two worker starts, fresh heartbeats, duplicate writer
refusal, identical pending deadlines and unchanged database digest. No
host mounts or provider calls are used. This drill requires pending trials
that do not need network access. It does not prove remote availability.

After cutover the remote ledger and heartbeat are authoritative. The
Mac dashboard's previous local ledger will be stale. Read the report on
the active host with the collector service using python scripts/forward_report.py.
Verify remote heartbeats and subsequent due observations from an independent
machine while the Mac sleeps before claiming continuity.
