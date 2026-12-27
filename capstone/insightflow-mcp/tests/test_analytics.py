from decimal import Decimal

from backend.agents.analytics_agent import calculate_business_metrics as calc
from backend.agents.report_agent import assemble_business_report


def sql(columns, rows, row_limit=100):
    return {"columns": columns, "rows": rows, "row_count": len(rows),
            "row_limit": row_limit, "sql": "SELECT 1", "error": None}


def test_revenue_total_aggregate_and_grouped_scope():
    out = calc(sql(["revenue"], [(Decimal("100.505"),)]), None, "revenue_total")
    assert out["metrics"]["total_revenue"] == Decimal("100.51")
    out = calc(sql(["category", "revenue"], [("a", 1), ("b", "2.5")]), None, "revenue_total")
    assert "total_revenue" not in out["metrics"]
    assert out["metrics"]["returned_rows_revenue_total"] == Decimal("3.50")


def test_average_order_value_and_zero_orders():
    out = calc(sql(["revenue", "order_count"], [(300, 3)]), None, "average_order_value")
    assert out["metrics"]["average_order_value"] == Decimal("100.00")
    out = calc(sql(["revenue", "order_count"], [(300, 0)]), None, "average_order_value")
    assert out["metrics"]["average_order_value"] is None and out["limitations"]


def test_month_over_month_growth_gap_and_zero():
    rows = [("2018-03", 150), ("2018-01", 100), ("2018-02", 0), ("2018-05", 10)]
    out = calc(sql(["month", "revenue"], rows), None, "month_over_month")
    assert [c["month"] for c in out["metrics"]["month_over_month"]] == ["2018-02"]  # Feb->Mar zero base, Mar->May gap
    text = " ".join(out["limitations"])
    assert "zero" in text and "missing" in text
    out = calc(sql(["month", "revenue"], [("2018-01", 100), ("2018-02", 150)]), None,
               "month_over_month")
    assert out["metrics"]["month_over_month"][0]["growth_pct"] == Decimal("50.00")


def test_category_contribution_scoped_to_returned_rows():
    out = calc(sql(["category", "revenue"], [("a", 75), ("b", 25)]), None, "category_contribution")
    assert out["metrics"]["contributions"][0]["share_pct"] == Decimal("75.00")
    assert "returned rows only" in " ".join(out["limitations"])


def test_rankings_deterministic_ties():
    out = calc(sql(["label", "revenue"], [("b", 5), ("a", 5), ("c", 9)]), None, "rankings")
    assert [r["label"] for r in out["metrics"]["ranking"]] == ["c", "a", "b"]


def test_row_limit_marks_truncation():
    out = calc(sql(["category", "revenue"], [("a", 1), ("b", 2)], row_limit=2), None, "rankings")
    assert any("truncated" in x for x in out["limitations"])


def test_validation_errors():
    assert calc(None, None, "rankings")["limitations"]
    assert calc(sql(["revenue"], [("abc",)]), None, "revenue_total")["metrics"] == {}
    assert calc(sql(["revenue"], [(True,)]), None, "revenue_total")["metrics"] == {}
    assert "missing" in calc(sql(["x"], [(1,)]), None, "revenue_total")["limitations"][0]
    assert "Unsupported" in calc(sql(["revenue"], [(1,)]), None, "bogus")["limitations"][0]
    err = sql(["revenue"], [(1,)]); err["error"] = "boom"
    assert calc(err, None, "revenue_total")["metrics"] == {}


def test_summary_uses_available_columns():
    out = calc(sql(["month", "revenue"], [("2018-01", 1), ("2018-02", 2)]), None, "summary")
    assert set(out["metrics"]) == {"returned_rows", "revenue_total", "month_over_month"}


def test_report_preserves_evidence_without_mutation():
    s = sql(["category", "revenue"], [("a", 75), ("b", 25)])
    rag = {"answer": "Customers mention delays.", "sources": [{"file": "x.pdf"}],
           "citations": [{"id": 1}], "error": None}
    analytics = calc(s, rag, "summary")
    before = (repr(s), repr(rag), repr(analytics))
    report = assemble_business_report("Top categories?", s, rag, analytics, [])
    assert (repr(s), repr(rag), repr(analytics)) == before
    assert report["supporting_evidence"]["sql_result"] == s
    assert report["supporting_evidence"]["sql_result"] is not s
    assert report["supporting_evidence"]["rag_citations"] == [{"id": 1}]
    assert report["major_findings"]["qualitative"] == ["Customers mention delays."]
    assert any("no causal link" in x for x in report["limitations"])
    for key in ("title", "executive_summary", "key_metrics", "recommendations"):
        assert report[key]


def test_report_with_no_evidence_and_errors():
    report = assemble_business_report("Q", None, None, None, [{"source": "sql", "error": "down"}])
    assert "insufficient" in report["executive_summary"]
    assert any("down" in x for x in report["limitations"])

    assert report["recommendations"] == ["Gather SQL or document evidence before making decisions."]



def test_truncated_single_row_is_not_overall_aggregate():
    out = calc(sql(["revenue"], [(5,)], row_limit=1), None, "revenue_total")
    assert "total_revenue" not in out["metrics"]
    assert out["metrics"]["possibly_truncated"] is True
    assert out["metrics"]["scope"] == "returned_rows"


def test_summary_nonempty_always_has_metrics_and_scope():
    out = calc(sql(["foo"], [(1,)]), None, "summary")
    assert out["metrics"]["returned_rows"]["rows_returned"] == 1
    out = calc(sql(["category", "revenue"], [("a", 2), ("b", 1)], row_limit=2), None, "summary")
    assert out["metrics"]["rankings"]["ranking"][0]["label"] == "a"
    assert out["metrics"]["returned_rows"]["possibly_truncated"] is True
    assert any("truncated" in x for x in out["limitations"])


def test_report_summary_flags_truncation():
    s = sql(["category", "revenue"], [("a", 2), ("b", 1)], row_limit=2)
    report = assemble_business_report("Q", s, None, calc(s, None, "summary"), [])
    assert isinstance(report["executive_summary"], str)
    assert "truncated" in report["executive_summary"]


def test_quantitative_category_report_preserves_labels_and_qualifies_recommendations():
    rows = [
        ("health_beauty", Decimal("1258681.34")),
        ("watches_gifts", Decimal("1205005.68")),
        ("bed_bath_table", Decimal("1036988.68")),
        ("sports_leisure", Decimal("988048.97")),
        ("computers_accessories", Decimal("911954.32")),
    ]
    result = sql(["category", "revenue"], rows)
    analytics = calc(result, None, "rankings")
    report = assemble_business_report(
        "Prepare a report on top revenue categories with recommendations.",
        result, None, analytics, [],
    )

    assert "health_beauty" in " ".join(analytics["findings"])
    assert "health_beauty" in report["executive_summary"]
    assert "health_beauty" in report["recommendations"][1]
    assert "hypothesis to investigate" in report["recommendations"][1]
    assert "do not establish profitability" in report["recommendations"][1]
    assert report["major_findings"]["qualitative"] == []
    assert any("do not establish profit margins" in item for item in report["limitations"])
