"""Safe rendering of distinct HTTP result contracts and evidence exports."""

import json
from decimal import Decimal, InvalidOperation
from numbers import Number

import streamlit as st

from backend.presentation import EXCERPT_UNAVAILABLE, english_metrics, english_rows
from frontend.api_client import APIClientError, Reply
from frontend.charts import DisplayDataError, make_chart, prepare_chart, result_table
from frontend.contracts import RAGResult, Report, SQLResult, Source, Workflow


def render_error(error: APIClientError):
    st.error(str(error))
    if error.request_id:
        st.caption(f"Request ID: {error.request_id}")


_COLUMN_LABELS = {
    "category": "Category",
    "product_category_name": "Category",
    "product_category_name_english": "Category",
    "customer_state": "Customer state",
    "seller_state": "Seller state",
    "state": "State",
    "order_status": "Order status",
    "payment_type": "Payment type",
    "review_score": "Review score",
    "month": "Month",
    "revenue": "Revenue (BRL)",
    "payment_value": "Payment value (BRL)",
    "average_order_value": "Average order value (BRL)",
    "order_count": "Orders",
    "customer_count": "Customers",
    "growth_pct": "Growth (%)",
    "share_pct": "Share (%)",
}


def _column_label(name):
    return _COLUMN_LABELS.get(name, name.replace("_", " ").strip().title())


def _format_numeric(value):
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return str(value)
    return f"{number:,f}"


def _table_formatters(columns):
    formatters = {}
    for column in columns:
        key = column.lower()
        if key in {"revenue", "payment_value", "average_order_value"}:
            formatters[column] = lambda value: f"R$ {_format_numeric(value)}"
        elif key.endswith("_pct"):
            formatters[column] = lambda value: f"{_format_numeric(value)}%"
        elif key in {"order_count", "orders", "customer_count", "rows_returned"}:
            def format_count(value):
                try:
                    number = Decimal(str(value))
                except (InvalidOperation, ValueError):
                    return str(value)
                return f"{number:,.0f}" if number == number.to_integral_value() else _format_numeric(value)
            formatters[column] = format_count
        elif "date" in key or key in {"month", "year"}:
            formatters[column] = lambda value: value.isoformat() if hasattr(value, "isoformat") else str(value)
    return formatters


def _aggregate_label(column):
    key = column.casefold()
    return (
        key in {
            "revenue", "total_revenue", "payment_value", "average_order_value",
            "order_count", "customer_count", "count", "count_all", "total",
            "growth_pct", "share_pct",
        }
        or key.endswith(("_count", "_total", "_sum", "_avg"))
    )


def _metric_text(column, value):
    formatted = _format_numeric(value)
    key = column.casefold()
    if key in {"revenue", "total_revenue", "payment_value", "average_order_value"}:
        return f"R$ {formatted}"
    if key.endswith("_pct"):
        return f"{formatted}%"
    if key in {"order_count", "customer_count", "count", "count_all"} or key.endswith("_count"):
        try:
            number = Decimal(str(value))
        except (InvalidOperation, ValueError):
            return formatted
        if number == number.to_integral_value():
            return f"{number:,.0f}"
    return formatted


def render_sql(columns, rows, sql=None, row_limit=None, key="sql"):
    del sql, row_limit
    if not columns:
        st.info("No tabular results are available for this request.")
        return
    if not rows:
        st.info("The query completed without matching rows.")
        return
    if len(rows) == 1 and len(columns) == 1 and _aggregate_label(columns[0]):
        try:
            number = Decimal(str(rows[0][0]))
        except (InvalidOperation, ValueError):
            number = None
        if number is not None and number.is_finite():
            st.metric(_column_label(columns[0]), _metric_text(columns[0], rows[0][0]))
            return
    try:
        displayed = english_rows(columns, rows)
        table = result_table(columns, displayed)
        formatters = _table_formatters(columns)
        table.columns = [_column_label(column) for column in columns]
        display_formatters = {
            _column_label(column): formatter for column, formatter in formatters.items()
        }
        table_style = table.style.format(display_formatters)
        st.dataframe(table_style, hide_index=True, width="stretch")
    except DisplayDataError as exc:
        st.warning(str(exc))


def render_chart(columns, rows, key="chart"):
    try:
        data = prepare_chart(columns, rows)
        st.plotly_chart(make_chart(data), width="stretch", key=key)
        st.caption(
            f"{data.unit}; chart labels and values come from returned rows. "
            "The accompanying table preserves the original numeric values."
        )
    except DisplayDataError as exc:
        st.info(str(exc))


def _render_chart_if_suitable(columns, rows, key):
    try:
        prepare_chart(columns, rows)
    except DisplayDataError:
        return
    render_chart(columns, rows, key)


def render_sources(sources: list[Source]):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        st.caption(
            "Retrieved excerpts are a bounded evidence sample, not population frequencies "
            "or proof of causality."
        )
        for source in sources:
            with st.expander(f"[{source.citation_id}] Source"):
                st.caption(source.citation)
                excerpt = source.english_text or source.text or EXCERPT_UNAVAILABLE
                st.text(excerpt)


def render_citations(citations):
    if not citations:
        return
    with st.expander(f"Sources ({len(citations)})"):
        for citation in citations:
            st.text(f"[{citation.get('citation_id', 'Source')}] {citation.get('citation', '')}")
        st.caption("Retrieved citations refer to a bounded sample, not population frequencies.")


_KPI_LABELS = {
    "total_revenue": "Revenue",
    "revenue": "Revenue",
    "average_order_value": "Average order value",
    "order_count": "Orders",
    "returned_rows_revenue_total": "Revenue in returned rows",
    "growth_pct": "Growth",
    "share_pct": "Share",
    "rows_returned": "Rows returned",
}


def _kpi_values(metrics):
    preferred = tuple(_KPI_LABELS)
    found = {}

    def visit(value):
        if not isinstance(value, dict):
            return
        for key, item in value.items():
            if key in _KPI_LABELS and isinstance(item, (Number, Decimal, str)) and not isinstance(item, bool):
                try:
                    numeric = Decimal(str(item))
                except (InvalidOperation, ValueError):
                    continue
                if numeric.is_finite():
                    found.setdefault(key, numeric)
            elif isinstance(item, dict):
                visit(item)

    visit(metrics or {})
    return [(key, found[key]) for key in preferred if key in found][:4]


def _top_ranked_value(metrics):
    if not isinstance(metrics, dict):
        return None
    ranked_by = metrics.get("ranked_by")
    ranking = metrics.get("ranking")
    if isinstance(ranking, list) and ranking and ranked_by in {"revenue", "order_count"}:
        item = next(
            (entry for entry in ranking if isinstance(entry, dict) and entry.get("rank") == 1),
            ranking[0],
        )
        if isinstance(item, dict) and isinstance(item.get("label"), str):
            try:
                value = Decimal(str(item.get("value")))
            except (InvalidOperation, ValueError):
                return None
            if value.is_finite():
                return ranked_by, item["label"], value
    for value in metrics.values():
        if isinstance(value, dict):
            ranked = _top_ranked_value(value)
            if ranked:
                return ranked
    return None


def render_kpis(metrics):
    items = _kpi_values(metrics)
    top = _top_ranked_value(metrics or {})
    if top and len(items) < 4:
        ranked_by, label, value = top
        display_value = _format_numeric(value)
        if ranked_by == "revenue":
            display_value = f"R$ {display_value}"
        items.append((f"Top group by {ranked_by.replace('_', ' ')}", f"{label} — {display_value}"))
    if not items:
        return
    columns = st.columns(len(items))
    for column, (key, value) in zip(columns, items):
        if key.startswith("Top group by "):
            column.metric(key, value)
            continue
        text = _format_numeric(value)
        if "revenue" in key or key == "average_order_value":
            text = f"R$ {text}"
        elif key.endswith("_pct"):
            text = f"{text}%"
        column.metric(_KPI_LABELS[key], text)


def _planned_specialists(plan):
    plan = plan if isinstance(plan, dict) else {}
    return [
        name for name, enabled in (
            ("SQL", bool(plan.get("sql_task"))),
            ("RAG", bool(plan.get("rag_task"))),
            ("Analytics", bool(plan.get("analytics"))),
            ("Report", bool(plan.get("report"))),
        ) if enabled
    ]


def _render_execution_details(
    *, route=None, plan=None, agents_executed=None, pending_tasks=None,
    activity_log=None, errors=None, sql_row_count=None, sql_row_limit=None,
):
    with st.expander("Execution details"):
        if route:
            st.caption(f"Route: {route}")
        planned = _planned_specialists(plan)
        if planned:
            st.caption("Planned agents: " + ", ".join(planned))
            executed = set(agents_executed or [])
            not_executed = [name for name in planned if name.casefold() not in executed]
            if not_executed:
                st.caption("Planned but not executed: " + ", ".join(not_executed))
        else:
            executed = set(agents_executed or [])
        skipped = [
            name for name in ("SQL", "RAG", "Analytics", "Report")
            if name not in planned and name.casefold() not in executed
        ]
        if plan is not None and skipped:
            st.caption("Skipped by plan: " + ", ".join(skipped))
        if agents_executed:
            st.caption("Executed agents: " + ", ".join(agents_executed))
        if pending_tasks:
            st.caption("Pending agents: " + ", ".join(pending_tasks))
        if activity_log:
            states = [
                f"{item.get('agent', 'node') if isinstance(item, dict) else item.agent}: "
                f"{'executed' if (item.get('success', False) if isinstance(item, dict) else item.success) else 'failed'}"
                for item in activity_log
            ]
            st.caption("Node outcomes: " + "; ".join(states))
        if errors:
            st.caption("Error categories: " + "; ".join(
                f"{error.get('agent', 'agent') if isinstance(error, dict) else error.agent} / "
                f"{error.get('category', 'unknown') if isinstance(error, dict) else error.category}"
                for error in errors
            ))
        if sql_row_count is not None or sql_row_limit is not None:
            count_text = str(sql_row_count) if sql_row_count is not None else "unknown"
            cap_text = str(sql_row_limit) if sql_row_limit is not None else "unknown"
            st.caption(f"SQL rows returned: {count_text}; row cap: {cap_text}.")


def english_evidence(evidence: dict) -> dict:
    sources = []
    for source in evidence.get("rag_sources") or []:
        sources.append({
            "id": source.get("id"), "citation_id": source.get("citation_id"),
            "citation": source.get("citation"), "score": source.get("score"),
            "english_translation": source.get("english_text") or EXCERPT_UNAVAILABLE,
            "review_id": (source.get("metadata") or {}).get("review_id"),
            "order_id": (source.get("metadata") or {}).get("order_id"),
        })
    sql = evidence.get("sql_result") or {}
    columns, rows = sql.get("columns", []), sql.get("rows", [])
    return {
        "sql_result": {**sql, "rows": english_rows(columns, rows)},
        "rag_sources": sources, "rag_citations": evidence.get("rag_citations", []),
        "disclosure": "English display only; exact original values remain in the original-evidence UI.",
    }


def report_markdown(report: Report, result: Workflow | None = None) -> str:
    sections = [f"# {report.title}", "## Executive summary", report.executive_summary,
                "## Key metrics", "```json", json.dumps(english_metrics(report.key_metrics), indent=2), "```"]
    for title, values in (
        ("Quantitative findings", report.major_findings.get("quantitative", [])),
        ("Qualitative observations", report.major_findings.get("qualitative", [])),
        ("Recommendations", report.recommendations), ("Limitations", report.limitations),
    ):
        sections += [f"## {title}", *[f"- {value}" for value in values]]
    sections += ["## Supporting evidence", "```json",
                 json.dumps(english_evidence(report.supporting_evidence), ensure_ascii=False, indent=2), "```"]
    if result:
        sections += ["## Workflow disclosure", f"Request ID: {result.request_id}",
                     f"Partial success: {result.partial_success}",
                     json.dumps([error.model_dump() for error in result.errors])]
    return "\n\n".join(sections)


def _unique_findings(values, summary):
    summary_lower = " ".join((summary or "").split()).casefold()
    findings = []
    seen = set()
    for value in values or []:
        if not isinstance(value, str) or not value.strip():
            continue
        normalized = " ".join(value.split()).casefold()
        if normalized not in summary_lower and normalized not in seen:
            findings.append(value)
            seen.add(normalized)
    return findings


def _render_report_sections(report, key_metrics, sql_columns, sql_rows, sources, citations, key):
    title = report.get("title") or "Business report"
    summary = report.get("executive_summary") or ""
    st.subheader(title)
    if summary:
        st.markdown(summary)
    metrics = report.get("key_metrics") or key_metrics or {}
    render_kpis(metrics)

    findings = report.get("major_findings") or {}
    quantitative = _unique_findings(findings.get("quantitative", []), summary)
    qualitative = _unique_findings(findings.get("qualitative", []), summary)
    if sql_columns:
        st.markdown("#### Quantitative results")
        if quantitative:
            for finding in quantitative:
                st.markdown(f"- {finding}")
        render_sql(sql_columns, sql_rows, key=key)
        if sql_rows:
            _render_chart_if_suitable(sql_columns, sql_rows, f"{key}_chart")
    elif quantitative:
        st.markdown("#### Quantitative findings")
        for finding in quantitative:
            st.markdown(f"- {finding}")
    if findings.get("qualitative"):
        st.markdown("#### Customer feedback")
        if qualitative:
            for finding in qualitative:
                st.markdown(f"- {finding}")
        else:
            st.caption("Customer feedback is summarized in the executive summary above.")
    recommendations = report.get("recommendations") or []
    if recommendations:
        st.markdown("#### Recommendations")
        for recommendation in recommendations:
            st.markdown(f"- {recommendation}")
    limitations = report.get("limitations") or []
    if limitations:
        st.markdown("#### Limitations")
        for limitation in limitations:
            st.markdown(f"- {limitation}")
    if sources:
        render_sources(sources)
    elif citations:
        render_citations(citations)


def render_assistant_message(message, key="answer"):
    workflow_data = message.get("workflow")
    if workflow_data is not None:
        result = workflow_data if isinstance(workflow_data, Workflow) else Workflow.model_validate(workflow_data)
        if result.partial_success:
            st.warning("PARTIAL ANSWER — some agents failed; available results are shown below.")
        report = result.report.model_dump(mode="python") if result.report else None
        if report:
            _render_report_sections(
                report, result.metrics, result.sql_columns, result.sql_rows,
                result.rag_sources, [item.model_dump() for item in result.citations], key,
            )
        else:
            if result.final_answer:
                st.markdown(result.final_answer)
            render_kpis(result.metrics)
            if result.sql_columns:
                render_sql(
                    result.sql_columns, result.sql_rows,
                    row_limit=result.sql_row_limit, key=key,
                )
                if result.sql_rows:
                    _render_chart_if_suitable(
                        result.sql_columns, result.sql_rows, f"{key}_chart",
                    )
            if result.rag_sources:
                render_sources(result.rag_sources)
            elif result.citations:
                render_citations([item.model_dump() for item in result.citations])
        _render_execution_details(
            route=result.route, plan=result.plan,
            agents_executed=result.agents_executed, pending_tasks=result.pending_tasks,
            activity_log=result.activity_log, errors=result.errors,
            sql_row_count=len(result.sql_rows) if result.sql_columns else None,
            sql_row_limit=result.sql_row_limit,
        )
        return

    content = message.get("content", "")
    evidence = message.get("evidence") or {}
    report = evidence.get("report")
    sql_columns, sql_rows = evidence.get("sql_columns") or [], evidence.get("sql_rows") or []
    if report:
        _render_report_sections(
            report, evidence.get("metrics") or {}, sql_columns, sql_rows,
            [], message.get("citations") or [], key,
        )
    else:
        if content:
            st.markdown(content)
        render_kpis(evidence.get("metrics") or {})
        if sql_columns:
            render_sql(sql_columns, sql_rows, key=key)
            if sql_rows:
                _render_chart_if_suitable(sql_columns, sql_rows, f"{key}_chart")
        if message.get("citations"):
            render_citations(message["citations"])
    _render_execution_details(
        route=message.get("route"), plan=evidence.get("plan"),
        agents_executed=evidence.get("agents_executed"),
        pending_tasks=evidence.get("pending_tasks"),
        errors=evidence.get("errors"),
        sql_row_count=evidence.get("sql_row_count", len(sql_rows) if sql_columns else None),
        sql_row_limit=evidence.get("sql_row_limit"),
    )


def render_reply(reply: Reply, key="answer"):
    result = reply.result
    if isinstance(result, Workflow):
        render_assistant_message({"workflow": result}, key)
    elif isinstance(result, SQLResult):
        if result.error:
            if result.error_category == "privacy":
                st.warning(result.error)
            else:
                st.warning("The SQL request could not complete. See Execution details.")
        elif result.rows and not (
            len(result.rows) == 1 and len(result.columns) == 1
            and _aggregate_label(result.columns[0])
        ):
            st.markdown("Structured SQL results:")
        render_sql(result.columns, result.rows, key=key)
        if result.rows:
            _render_chart_if_suitable(result.columns, result.rows, f"{key}_chart")
        _render_execution_details(
            route="SQL", agents_executed=["SQL"],
            sql_row_count=len(result.rows), sql_row_limit=result.row_limit,
            errors=[{
                "agent": "SQL", "category": result.error_category or "query",
            }] if result.error else [],
        )
    elif isinstance(result, RAGResult):
        if result.insufficient_evidence:
            st.warning("Retrieved evidence is insufficient; no supported answer is available.")
        else:
            st.markdown(result.answer)
        if result.sources:
            render_sources(result.sources)
        elif result.citations:
            render_citations([item.model_dump() for item in result.citations])
        _render_execution_details(
            route="RAG", agents_executed=["RAG"],
            errors=[{
                "agent": "RAG", "category": "insufficient_evidence",
            }] if result.insufficient_evidence else [],
        )
