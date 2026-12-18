# Oracle Always Free forward worker

Scope is the existing BTC/ETH 4h forward study only. No public web service,
broker account, login database or trading keys are needed.

1. Check Always Free eligibility and remaining home region quota. Use one
   Ubuntu ARM Ampere A1 Flex instance, 1 OCPU, 4 GB RAM and a 50 GB boot disk
   only if covered. No paid fallback. Restrict SSH to the operator IP and
   verify the host key independently. Enable time sync and Docker Compose v2.
2. Build locally on ARM from the project root, then run the private drill.

```sh
export DOCKER_CONTEXT=colima-quant-pilot
docker-buildx build --load -f deploy/oci/Dockerfile -t quant-forward:oci .
.venv/bin/python -c 'from scripts.forward_drill import drill; drill("quant-forward:oci")'
```

3. Transfer only the tested image and compose.yaml via authenticated SSH.
   Match docker image inspect IDs on both ends. Never upload the checkout,
   credentials or state directory. Run from the remote Compose directory.

```sh
docker compose config --quiet
docker run --rm --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges quant-forward:oci python scripts/forward_probe.py
```

4. If either market is unavailable, keep the Mac active. Otherwise follow
   [the single writer procedure](../../docs/forward-handoff.md) with this
   compose.yaml. The service is collector and its volume is ledger. No
   registration, backfill or second writer. Perform the final export only
   after verifying the Mac schedule is stopped. Keep a private rollback copy.
5. Confirm a changing heartbeat, matching trial counts, pending deadlines
   and the next due observation. Monitor from outside the VM. Docker
   restarts an exited worker but an unhealthy status alone does not restart
   it. Oracle may reclaim idle instances. Never use down -v on this project.
