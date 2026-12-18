# Private research pilot

One Linux host, one web process, optional independent BTC/ETH observation worker. Paper scheduling and streams default off. No broker or public ingress. Container risk rules use the packaged defaults. Review them before any paper experiments. Run from the checkout root with Compose v2 (or substitute docker-compose for docker compose).

## Start locally

Use a fresh project and port. Keep the existing desktop collector running separately. Never copy active SQLite files.

```sh
export QUANT_PORT=18000
docker compose build web
docker compose run --rm --no-deps maintenance python scripts/admin.py create
docker compose up -d --no-build --wait web
curl -fsS http://127.0.0.1:18000/readyz
curl -i http://127.0.0.1:18000/api/paper
```

Expect ready true and HTTP 401 respectively. Sign in at http://127.0.0.1:18000. For a restored instance with existing users skip admin creation. For [PostgreSQL](postgres-migration.md) replace each web invocation with docker compose -f compose.yaml -f deploy/postgres.yaml and keep the same project name. Confirm UID 10001 can read the secret. Missing credentials or unsafe roles must block access. SQLite remains the default.

The web health check tests local account storage and optional PostgreSQL permissions. It does not establish feed freshness. Check quote timestamps and provider diagnostics separately. Use /livez for process liveness. Review docker compose logs --tail 100 web before restarting. The drill override disables outbound network access for disposable test projects only.

## Collector handoff

Leave the forward profile off unless transferring a registered ledger. Stop its old writer before snapshotting. Place validation.db in the empty forward volume, never copy lock or heartbeat files, then run

```sh
docker compose run --rm -T maintenance python scripts/collect_forward.py --check
docker compose --profile forward up -d --no-build --wait collector
docker compose exec -T collector python scripts/collect_forward.py --health
```

A changed model, absent registration or missing data needs investigation. Do not reset the trial. Check pending observation deadlines before downtime. On rollback stop this writer and transfer its latest verified ledger before restarting the original writer.

## Cold backup and recovery

Stop all writers. Include a matching PostgreSQL dump if enabled. Use a unique snapshot directory, keep signed checksums separately and export an encrypted copy off-host. The named vault alone cannot protect against host loss.

```sh
docker compose --profile forward stop web collector
docker compose run --rm -T maintenance python scripts/workspace_backup.py backup /data /vault/snap1 --forward /forward --cache /cache
docker compose run --rm -T maintenance python scripts/workspace_backup.py verify /vault/snap1
docker compose run --rm -T maintenance python scripts/workspace_backup.py restore /vault/snap1 /vault/recovered
```

Confirm expected databases exist. A never-started collector or journal can have no file. Restore to **empty volumes in a new project**, mounting the recovery directory read-only. Copy auth.db and accounts/ to /data, journal.db to /cache and validation.db to /forward as UID 10001. Protect these files as private. The tool clears sessions, revokes unused invitations and turns off SQLite auto entry. Check two users, trade counts, balances and validation fingerprints before changing over. Keep the original volumes offline. For code rollback select the previous immutable QUANT_IMAGE digest and compatible data snapshot. Never use down -v on a pilot with user data.

## Optional AWS rehearsal

Budget and approve costs first. Review [public IPv4 charges](https://aws.amazon.com/vpc/pricing/), compute, retained storage, backups, ECR, monitoring and transfer. This is a single-host template with no availability guarantee. External PostgreSQL is separate and requires private networking and explicit egress changes.

1. Run cfn-lint -r us-east-1 -t deploy/pilot.yaml. Build and scan a linux/arm64 image, push only after approval to a private same-region ECR repository and record its digest.
2. Review a CloudFormation change set for deploy/pilot.yaml with CAPABILITY_IAM. Supply Vpc, Subnet with internet gateway, Repository, Digest and AlertTopic with confirmed subscribers. The host has a public IPv4 address for outbound connectivity and no inbound rules. Review IAM and costs before execution.
3. Use [Session Manager](https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-sessions-start.html) to check cloud-init status --wait, /etc/quant-image and systemctl status quant-health.timer. Transfer the reviewed deploy/host.sh to the host, verify its hash, then run sudo bash host.sh admin and sudo bash host.sh web. Use the collector command only after a coordinated handoff. The host script uses SQLite and Docker volumes quant-state, quant-cache and quant-trial.
4. Forward remote port 8000 to localhost 18000 with AWS-StartPortForwardingSession. Repeat the access tests. Confirm that stopping the web service trips the alarm after two missed or failed five-minute periods and that recovery clears it. Reboot and verify the timer, containers and data. Confirm a daily backup completes and restore it in isolation. Never allow a restored worker to run alongside the original. Check that old sessions and auto entry are disabled before reconnecting.
5. For upgrades explicitly pull and verify the new digest, stop and remove only the old containers after backup, update /etc/quant-image and recreate them. Do not rely on cloud-init rerunning after stack updates. The root disk and backup vault are retained on deletion. Inventory them and review retention costs.

Do not open public access until access control, data redistribution rights, HTTPS, abuse controls, recovery and load testing have been reviewed.

See [local load measurements and operating limits](pilot-performance.md) before sizing the pilot.
