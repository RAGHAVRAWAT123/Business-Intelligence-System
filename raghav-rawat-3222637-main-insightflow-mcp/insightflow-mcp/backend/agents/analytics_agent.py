"""Analytics agent (Phase 4): deterministic Decimal business metrics."""

from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

METRICS = (
    "summary",
    "revenue_total",
    "average_order_value",
    "month_over_month",
    "category_contribution",
    "rankings",
)
CENT = Decimal("0.01")
GROUP_COLUMNS = ("category", "label")


class _InputError(Exception):
    pass


def _to_decimal(value, field):
    if isinstance(value, bool) or value is None:
        raise _InputError(f"Column '{field}' contains a non-numeric value.")
    try:
        number = value if isinstance(value, Decimal) else Decimal(str(value).strip())
    except InvalidOperation:
        raise _InputError(f"Column '{field}' contains a non-numeric value.")
    if not number.is_finite():
        raise _InputError(f"Column '{field}' contains a non-finite value.")
    return number


def _to_month(value):
    """Return (year, month) from 'YYYY-MM', 'YYYY-MM-DD...', date or datetime."""
    if isinstance(value, (date, datetime)):
        return value.year, value.month
    if isinstance(value, str):
        parts = value.strip()[:10].split("-")
        if len(parts) >= 2 and len(parts[0]) == 4 and parts[0].isdigit() and parts[1].isdigit():
            year, month = int(parts[0]), int(parts[1])
            if 1 <= month <= 12:
                return year, month
    raise _InputError("Column 'month' contains an invalid month value.")


def _month_label(ym):
    return f"{ym[0]:04d}-{ym[1]:02d}"


def _money(value):
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def _validate(sql_result):
    """Return (columns, rows, limitations, truncated); raise _InputError if unusable."""
    if not isinstance(sql_result, dict):
        raise _InputError("No SQL result was provided.")
    if sql_result.get("error"):
        raise _InputError(f"SQL result has an error: {sql_result['error']}")
    columns, rows = sql_result.get("columns"), sql_result.get("rows")
    if not isinstance(columns, list) or not isinstance(rows, list):
        raise _InputError("SQL result must contain 'columns' (list) and 'rows' (list).")
    for row in rows:
        if not isinstance(row, (tuple, list)) or len(row) != len(columns):
            raise _InputError("SQL result rows do not match the columns.")
    if not rows:
        raise _InputError("SQL result returned no rows.")

    limitations = []
    row_limit = sql_result.get("row_limit")
    reported = sql_result.get("row_count")
    reached = isinstance(row_limit, int) and row_limit > 0 and len(rows) >= row_limit
    if reached or (isinstance(reported, int) and reported > len(rows)):
        limitations.append(
            f"The SQL result reached its row limit ({row_limit}) and may be truncated; "
            "metrics describe only the returned rows, not the full dataset."
        )
    return columns, rows, limitations, bool(limitations)


def _records(columns, rows, required):
    missing = [name for name in required if name not in columns]
    if missing:
        raise _InputError(f"SQL result is missing required column(s): {', '.join(missing)}.")
    return [dict(zip(columns, row)) for row in rows]


def _group_column(columns):
    for name in GROUP_COLUMNS:
        if name in columns:
            return name
    raise _InputError("SQL result needs a 'category' or 'label' column.")


def _is_overall_aggregate(columns, rows, truncated=False):
    return not truncated and len(rows) == 1 and set(columns) <= {"revenue", "order_count"}


def _revenue_total(columns, rows, truncated=False):
    records = _records(columns, rows, ["revenue"])
    total = _money(sum((_to_decimal(r["revenue"], "revenue") for r in records), Decimal(0)))
    if _is_overall_aggregate(columns, rows, truncated):
        metrics = {"total_revenue": total, "scope": "aggregate_row"}
        findings = [f"Total revenue from the aggregated query result is {total}."]
    else:
        metrics = {"returned_rows_revenue_total": total, "rows_included": len(rows),
                   "scope": "returned_rows"}
        findings = [f"Revenue across the {len(rows)} returned rows sums to {total} "
                    "(scoped to returned rows, not necessarily the whole dataset)."]
    return metrics, findings, []


def _average_order_value(columns, rows, truncated=False):
    records = _records(columns, rows, ["revenue", "order_count"])
    revenue = sum((_to_decimal(r["revenue"], "revenue") for r in records), Decimal(0))
    orders = sum((_to_decimal(r["order_count"], "order_count") for r in records), Decimal(0))
    scope = "aggregate_row" if _is_overall_aggregate(columns, rows, truncated) else "returned_rows"
    if orders <= 0:
        return ({"average_order_value": None, "scope": scope}, [],
                ["Average order value is undefined because total order_count is not positive."])
    aov = _money(revenue / orders)
    metrics = {"average_order_value": aov, "revenue": _money(revenue),
               "order_count": orders, "scope": scope}
    findings = [f"Average order value is {aov} ({_money(revenue)} revenue / {orders} orders, "
                f"scope: {scope.replace('_', ' ')})."]
    limitations = []
    if scope == "returned_rows" and len(rows) > 1:
        limitations.append("Order counts are summed across returned groups; orders that span "
                           "several groups would be counted more than once.")
    return metrics, findings, limitations


def _month_over_month(columns, rows):
    records = _records(columns, rows, ["month", "revenue"])
    by_month = {}
    for r in records:
        ym = _to_month(r["month"])
        if ym in by_month:
            raise _InputError(f"Duplicate month in SQL result: {_month_label(ym)}.")
        by_month[ym] = _to_decimal(r["revenue"], "revenue")

    months = sorted(by_month)
    series, changes, findings, limitations = [], [], [], []
    for i, ym in enumerate(months):
        series.append({"month": _month_label(ym), "revenue": _money(by_month[ym])})
        if i == 0:
            continue
        prev = months[i - 1]
        if (ym[0] * 12 + ym[1]) - (prev[0] * 12 + prev[1]) != 1:
            limitations.append(f"Months between {_month_label(prev)} and {_month_label(ym)} are "
                               "missing from the result; no growth was computed across the gap.")
            continue
        if by_month[prev] == 0:
            limitations.append(f"Growth for {_month_label(ym)} is undefined because "
                               f"{_month_label(prev)} revenue is zero.")
            continue
        growth = _money((by_month[ym] - by_month[prev]) / by_month[prev] * 100)
        changes.append({"month": _month_label(ym), "previous_month": _month_label(prev),
                        "revenue": _money(by_month[ym]),
                        "previous_revenue": _money(by_month[prev]), "growth_pct": growth})
        findings.append(f"Revenue in {_month_label(ym)} changed {growth}% versus "
                        f"{_month_label(prev)}.")

    if len(months) < 2:
        limitations.append("At least two months are needed for month-over-month growth.")
    metrics = {"monthly_revenue": series, "month_over_month": changes}
    if changes:
        best = max(changes, key=lambda c: c["growth_pct"])
        worst = min(changes, key=lambda c: c["growth_pct"])
        metrics["trend"] = {
            "strongest_growth": best, "weakest_growth": worst,
            "periods_up": sum(1 for c in changes if c["growth_pct"] > 0),
            "periods_down": sum(1 for c in changes if c["growth_pct"] < 0),
        }
    return metrics, findings, limitations


def _category_contribution(columns, rows):
    group = _group_column(columns)
    records = _records(columns, rows, [group, "revenue"])
    values = [(str(r[group]), _to_decimal(r["revenue"], "revenue")) for r in records]
    total = sum((v for _, v in values), Decimal(0))
    limitations = ["Contribution is a share of the returned rows only, not of overall revenue."]
    if total <= 0:
        return ({"returned_rows_revenue_total": _money(total), "contributions": []}, [],
                limitations + ["Contribution is undefined because returned revenue is not positive."])
    ranked = sorted(values, key=lambda x: (-x[1], x[0]))
    contributions = [{"label": name, "revenue": _money(v), "share_pct": _money(v / total * 100)}
                     for name, v in ranked]
    top = contributions[0]
    findings = ["Among the returned rows, the first ranked group contributes the most revenue "
                f"({top['share_pct']}% of {_money(total)})."]
    return ({"returned_rows_revenue_total": _money(total), "contributions": contributions,
             "scope": "returned_rows"}, findings, limitations)


def _rankings(columns, rows):
    group = _group_column(columns)
    value_col = "revenue" if "revenue" in columns else "order_count"
    records = _records(columns, rows, [group, value_col])
    values = [(str(r[group]), _to_decimal(r[value_col], value_col)) for r in records]
    ranked = sorted(values, key=lambda x: (-x[1], x[0]))
    shown = _money if value_col == "revenue" else (lambda v: v)
    ranking = [{"rank": i, "label": n, "value": shown(v)} for i, (n, v) in enumerate(ranked, 1)]
    findings = [
        f"Ranked by {value_col} among returned rows, {ranking[0]['label']} is highest "
        f"at {ranking[0]['value']}; {ranking[-1]['label']} is lowest "
        f"at {ranking[-1]['value']}."
    ]
    return ({"ranked_by": value_col, "ranking": ranking, "scope": "returned_rows"}, findings,
            ["Rankings only compare the returned rows."])


_CALCULATORS = {
    "revenue_total": _revenue_total,
    "average_order_value": _average_order_value,
    "month_over_month": _month_over_month,
    "category_contribution": _category_contribution,
    "rankings": _rankings,
}


def _empty(*limitations):
    return {"metrics": {}, "findings": [], "limitations": list(limitations)}


def calculate_business_metrics(sql_result, rag_result, metric):
    """Compute deterministic metrics from SQL rows. rag_result is accepted but never used
    for arithmetic (qualitative context only)."""
    if metric not in METRICS:
        return _empty(f"Unsupported metric '{metric}'. Supported: {', '.join(METRICS)}.")
    try:
        columns, rows, limitations, truncated = _validate(sql_result)
        if metric == "summary":
            return _summary(columns, rows, limitations, truncated)
        metrics, findings, extra = _call(metric, columns, rows, truncated)
    except _InputError as exc:
        return _empty(str(exc))
    metrics["rows_returned"] = len(rows)
    metrics["possibly_truncated"] = truncated
    return {"metrics": metrics, "findings": findings, "limitations": limitations + extra}


def _call(name, columns, rows, truncated):
    if name in ("revenue_total", "average_order_value"):
        return _CALCULATORS[name](columns, rows, truncated)
    return _CALCULATORS[name](columns, rows)


def _summary(columns, rows, limitations, truncated):
    """Run every metric whose columns are present; always describe the returned rows."""
    metrics = {"returned_rows": {"rows_returned": len(rows), "columns": list(columns),
                                 "possibly_truncated": truncated}}
    findings = [f"The query returned {len(rows)} row(s)"
                + (" and may be truncated." if truncated else ".")]
    has_group = any(c in columns for c in GROUP_COLUMNS)
    has_value = bool({"revenue", "order_count"} & set(columns))
    wanted = {
        "revenue_total": "revenue" in columns,
        "average_order_value": {"revenue", "order_count"} <= set(columns),
        "month_over_month": {"month", "revenue"} <= set(columns),
        "category_contribution": has_group and "revenue" in columns,
        "rankings": has_group and has_value,
    }
    for name, applicable in wanted.items():
        if not applicable:
            continue
        try:
            result, found, extra = _call(name, columns, rows, truncated)
        except _InputError as exc:
            limitations.append(f"{name} skipped: {exc}")
            continue
        metrics[name] = result
        findings += found
        limitations += [x for x in extra if x not in limitations]
    if len(metrics) == 1:
        limitations.append("No revenue, order_count, month or category/label metrics could be "
                           "calculated from the returned columns.")
    return {"metrics": metrics, "findings": findings, "limitations": limitations}
