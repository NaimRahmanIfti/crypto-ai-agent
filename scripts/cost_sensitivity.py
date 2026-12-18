"""Print the November paper audit cost sensitivity report offline."""
import hashlib
import json
from decimal import Decimal
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "reports/audit/paper.json"
# The commentary interprets this specific historical sample.
NOVEMBER_SHA256 = "20e72e7ca26f2726f1cb84bdcc2f24e9b3c5722421270b0753fa3bea268ec7f0"
PERCENTAGES = (0, 25, 50, 75, 100, 125, 150, 200)


def scenarios(row):
    """Return net USD by cost percentage and the break-even cost fraction."""
    n = row["n"]
    gross, cost, net = (Decimal(str(row[key])) for key in ("gross_pnl", "cost", "pnl"))
    if type(n) is not int or n < 0 or not all(x.is_finite() for x in (gross, cost, net)):
        raise ValueError("Invalid count or non-finite audit amount")
    if cost < 0 or gross - cost != net:
        raise ValueError("Expected nonnegative costs and gross minus cost equal to net")
    if not n:
        if gross or cost:
            raise ValueError("Amounts without closed trades")
        return {}, None
    values = {p: gross - cost * p / 100 for p in PERCENTAGES}
    return values, gross / cost if cost and gross >= 0 else None


def threshold(values, fraction):
    if not values:
        return "N/A"
    if values[0] < 0:
        return "Impossible"
    if fraction is None:
        return "Always flat" if not values[0] else "Always positive"
    if fraction < 1:
        return f"{fraction:.2%} (cut {1 - fraction:.2%})"
    return f"{fraction:.2%}"


def render(raw):
    digest = hashlib.sha256(raw).hexdigest()
    if digest != NOVEMBER_SHA256:
        raise ValueError("November audit changed. Review the snapshot and commentary before regenerating.")
    audit = json.loads(raw, parse_float=Decimal)
    start, end = audit["created_range_utc"]
    lines = [
        "# November 2026 paper audit · Cost sensitivity",
        "",
        "**Neither book breaks even at zero cost.** The shadow book loses $1,078.86 "
        "before costs. Modeled costs add $3,416.21, bringing the loss to $4,495.07. "
        "The account has only two closed trades.",
        "",
        f"Source [paper.json](audit/paper.json), captured {audit['generated_at']}. "
        f"Ledger creation dates span {start[:10]} through {end[:10]} UTC, a partial month.",
        "",
        f"Input SHA-256 `{digest}`",
        "",
        "## Closed trades by book",
        "",
        "All amounts are USD. Each column scales the recorded total modeled cost "
        "while holding trades, fills and sizes fixed. Net = gross − multiplier × cost. "
        "0% gives gross P&L and 100% reproduces audited net P&L. "
        "The audit reports cents. Scenario amounts round to the nearest cent with ties to even.",
        "",
        "| Book | Closed | Cost | " + " | ".join(f"{p}%" for p in PERCENTAGES) + " |",
        "|---|" + "---:|" * (2 + len(PERCENTAGES)),
    ]
    detail = []
    for book in ("account", "shadow"):
        row = audit["books"][book]
        values, _ = scenarios(row)
        amounts = " | ".join(f"{values[p]:,.2f}" if values else "N/A" for p in PERCENTAGES)
        lines.append(f"| {book} | {row['n']} | {row['cost']:,.2f} | {amounts} |")
        detail.append((book, row))

    lines += [
        "",
        "## Break-even by book and shadow subgroup",
        "",
        "The break-even cost is gross P&L divided by modeled cost, expressed as a "
        "percentage of that cost. A cut is the reduction from 100% needed to reach zero. "
        "Above 100%, the sample could absorb more cost. Negative gross makes break-even "
        "impossible at any nonnegative cost. The last column shows the additional gross "
        "profit needed per close at current costs, floored at zero.",
        "",
        "| Sample | Closed | Gross | Cost | Net at 50% | Net at 100% | Net/close at 100% | Break-even cost | Gap/close |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dimension in ("timeframe", "side"):
        groups = [g for g in audit["groups"] if g["book"] == "shadow" and g["dimension"] == dimension]
        if dimension == "timeframe":
            groups.sort(key=lambda g: int(g["value"][:-1]) * {"m": 1, "h": 60, "d": 1440}[g["value"][-1]])
        detail.extend((f"shadow {g['value']}", g) for g in groups)
    for label, row in detail:
        values, fraction = scenarios(row)
        if not values:
            continue
        mean = values[100] / row["n"]
        lines.append(
            f"| {label} | {row['n']} | {values[0]:,.2f} | {row['cost']:,.2f} | "
            f"{values[50]:,.2f} | {values[100]:,.2f} | {mean:,.2f} | "
            f"{threshold(values, fraction)} | {max(0, -mean):,.2f} |"
        )
    lines += [
        "",
        "The 1m and 3m samples would need roughly 99% cost cuts. The 30m sample "
        "turns positive at half cost, but covers only 25 closes. The 4h result "
        "comes from a single trade. These comparisons cannot establish a durable edge.",
        "",
        "## Limits",
        "",
        "- Excluded records include 2 open account trades and 50 open, 2 cancelled "
        "and 9 void shadow trades. No open positions are marked to market.",
        "- Timeframe and side regroup the same shadow trades. Do not add those rows "
        "or pool the books. Overlapping trades may be dependent.",
        "- This is arithmetic on aggregates. There is no fill replay, fee/slippage split "
        "or traded notional for a basis-point threshold. Scenario win rates, profit factors, "
        "drawdowns and confidence intervals cannot be reconstructed reliably.",
        "- Missing data caused void trades, which may bias coverage. Legacy regime "
        "and policy versions are unknown.",
        "- Shadow trades have no shared capital constraint. Their sum is not a portfolio return.",
        "- Paper costs have no broker reconciliation. The audit lacks funding, borrow, "
        "dividends, queue position and actual bid/ask data.",
        "",
        "Regenerate from the repository root with "
        "`python3 -B scripts/cost_sensitivity.py > reports/cost-sensitivity.md`.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(render(SOURCE.read_bytes()), end="")
