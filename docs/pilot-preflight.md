# Public pilot preflight

Run from the repository root in the proposed deployment environment. The first command lists blockers without reading stdin. The second consumes a sanitized review object.

```sh
python3 -B scripts/pilot_preflight.py
python3 -B scripts/pilot_preflight.py --stdin < sanitized-review.json
```

Only exit 0 from a **review run** passes. Exit 1 means missing or unsafe evidence. Exit 2 means invalid input or arguments. Treat every failure as a stop. Help only prints usage.

Set `SECURE_COOKIES=1`, `QUANT_DEMO=0`, `QUANT_PAPER_AUTOSTART=0`, one DNS name in `ALLOWED_HOSTS` and exactly `https://` followed by that host in `QUANT_PUBLIC_ORIGIN`. The CLI checks syntax locally. Follow the [security runbook](production-security.md) for key provisioning, administrator enrollment and runtime checks.

## Prepare the review

Start with this deliberately blocked example. Never pipe actual config, environment dumps, credentials or approval documents into the CLI. Use UTF-8 JSON up to 64 KiB with unique fields.

```json
{
  "inventory_complete": false,
  "sources": {
    "venue": {"approved": false, "reference": ""}
  },
  "legal": {"approved": false, "reference": ""},
  "config_keys": ["budget", "paper_costs.crypto.fee_bps"],
  "config_secret_free": false,
  "https_proxy": false,
  "tenant_isolation": false,
  "research_only": false
}
```

- Inventory every enabled provider including fallback feeds and news. Use lowercase source IDs beginning with a letter, up to 64 letters, digits, underscores or hyphens. Require written rights for the uses and regions in the [pilot plan](product-launch.md) before marking each approved and the inventory complete.
- Record counsel's approval for this audience, product and jurisdictions separately. Use internal review IDs such as `DATA-123` and `LAW-456` (2–16 uppercase letters, hyphen, 1–12 digits starting with a nonzero digit).
- Supply all dotted risk config leaf names from a sanitized inventory. The CLI allows only known [risk defaults](../engine/agents/config.py) and [cost fields](../engine/costs.py). Unknown names block. Confirm separately that all configuration is free of embedded secrets.
- Confirm HTTPS termination with a loopback backend, authenticated tenant isolation tested across accounts, and research-only operation without broker access. Leave unverified flags false. Verify the actual deployed databases and proxy before confirming isolation.

A pass checks declarations and selected environment settings only. It cannot verify references, inventory completeness, hidden values or running infrastructure. It grants no deployment or trading authority. The CLI never opens local config or state, imports the application, starts workers or contacts providers.

Run the isolated tests with `python3 -B -m unittest discover -s tests -p test_pilot_preflight.py -v`.
