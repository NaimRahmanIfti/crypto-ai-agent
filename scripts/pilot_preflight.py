"""Offline gate for an invite-only research pilot. See docs/pilot-preflight.md."""

import json
import os
import re
import sys

FIELDS = {"sources", "inventory_complete", "legal", "config_keys",
          "config_secret_free", "https_proxy", "tenant_isolation", "research_only"}
HOST_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", re.I)
# Mirror the public defaults without importing stateful application modules.
RISK_KEYS = set("""
equity_mark_seconds equity_min_returns equity_min_span_days max_gross_exposure_pct
max_asset_exposure_pct max_symbol_exposure_pct block_opposing_positions budget
max_drawdown_pct max_horizon_vol_pct correlation_threshold max_correlated_exposure_pct entry_cost_multiplier
max_loss_per_trade max_position_pct cash_buffer_pct max_open_risk_pct
max_open_positions revenge_window_hours daily_loss_halt weekly_loss_halt
min_replay_edge flat_by paper_every_minutes paper_min_trades paper_block_trades
""".split())
for asset in ("crypto", "stock"):
    RISK_KEYS.add(f"max_quote_age_seconds.{asset}")
    for cost in ("fee_bps", "spread_bps", "slippage_bps", "borrow_apr_pct", "funding_bps_per_day"):
        RISK_KEYS.add(f"paper_costs.{asset}.{cost}")


def valid_hosts(raw):
    for host in raw.lower().split(","):
        labels = host.strip().split(".")
        if (len(labels) < 2 or len(host.strip()) > 253
                or not all(HOST_LABEL.fullmatch(label) for label in labels)
                or not re.fullmatch("[a-z]{2,63}", labels[-1])
                or labels[-1] in {"localhost", "local", "internal", "invalid"}):
            return False
    return True


def approved(record):
    return (isinstance(record, dict) and set(record) == {"approved", "reference"}
            and record["approved"] is True
            and isinstance(record["reference"], str)
            and re.fullmatch(r"[A-Z]{2,16}-[1-9][0-9]{0,11}", record["reference"]))


def safe_keys(keys):
    return (isinstance(keys, list) and bool(keys)
            and all(isinstance(key, str) and key in RISK_KEYS for key in keys))


def blockers(review, env):
    if not isinstance(review, dict):
        review = {}
    errors = []
    if review.keys() - FIELDS:
        errors.append("Unexpected review fields. Supply only sanitized metadata.")
    sources = review.get("sources")
    if (review.get("inventory_complete") is not True
            or not isinstance(sources, dict) or not sources
            or not all(re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", name)
                       and approved(record) for name, record in sources.items())):
        errors.append("Source rights require a complete inventory and written approval per source.")
    if not approved(review.get("legal")):
        errors.append("Legal review requires documented approval for this pilot.")
    if review.get("config_secret_free") is not True or not safe_keys(review.get("config_keys")):
        errors.append("Config secret risk. Review all keys and confirm no embedded credentials.")
    if not valid_hosts(env.get("ALLOWED_HOSTS", "")):
        errors.append("Set ALLOWED_HOSTS to explicit pilot DNS names.")
    if env.get("QUANT_PUBLIC_ORIGIN") != "https://" + env.get("ALLOWED_HOSTS", "") or "," in env.get("ALLOWED_HOSTS", ""):
        errors.append("Set QUANT_PUBLIC_ORIGIN to the single HTTPS host in ALLOWED_HOSTS.")
    if env.get("QUANT_DEMO", "0") != "0":
        errors.append("Disable demo data for the HTTPS pilot.")
    if env.get("SECURE_COOKIES") != "1":
        errors.append("Set SECURE_COOKIES=1.")
    if env.get("QUANT_PAPER_AUTOSTART") != "0":
        errors.append("Set QUANT_PAPER_AUTOSTART=0.")
    for field, message in (
        ("https_proxy", "Verify HTTPS proxy and loopback-only backend."),
        ("tenant_isolation", "Verify authenticated tenant isolation."),
        ("research_only", "Confirm research only, without broker access or live trading."),
    ):
        if review.get(field) is not True:
            errors.append(message)
    return errors


def unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError
    return result


def main():
    args = sys.argv[1:]
    if args in (["-h"], ["--help"]):
        print("Usage: python3 scripts/pilot_preflight.py --stdin < sanitized-review.json")
        return 0
    if args and args != ["--stdin"]:
        print("BLOCKED: unsupported arguments. See --help.")
        return 2
    review = {}
    if args:
        try:
            data = sys.stdin.buffer.read(65537)
            if len(data) > 65536:
                raise ValueError
            review = json.loads(data.decode("utf-8"), object_pairs_hook=unique_fields)
            if not isinstance(review, dict):
                raise ValueError
        except (ValueError, OSError, RecursionError):
            print("BLOCKED: invalid or unreadable review JSON.")
            return 2
    errors = blockers(review, os.environ)
    for error in errors:
        print("BLOCKED:", error)
    if errors:
        return 1
    print("PASS: pilot declarations and local settings checked. No deployment authorized.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
