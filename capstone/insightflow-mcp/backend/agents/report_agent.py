"""Report agent (Phase 4): deterministic, evidence-grounded report assembly."""

from copy import deepcopy


def _error_text(error):
    if isinstance(error, dict):
        source = error.get("source") or error.get("agent") or "pipeline"
        return f"{source}: {error.get('error') or error.get('message') or error}"
    return str(error)


def assemble_business_report(question, sql_result, rag_result, analytics_result, errors):
    sql_result = deepcopy(sql_result)
    rag_result = deepcopy(rag_result)
    analytics = deepcopy(analytics_result) or {}
    errors = deepcopy(errors) or []

    metrics = analytics.get("metrics") or {}
    findings = list(analytics.get("findings") or [])
    ranking = (
        metrics.get("ranking")
        or (metrics.get("rankings") or {}).get("ranking")
    )
    ranked_by = (
        metrics.get("ranked_by")
        or (metrics.get("rankings") or {}).get("ranked_by")
    )
    limitations = list(analytics.get("limitations") or [])
    limitations += [f"Error: {_error_text(e)}" for e in errors]

    sql_ok = bool(sql_result) and not sql_result.get("error") and bool(sql_result.get("rows"))
    rag_ok = bool(rag_result) and not rag_result.get("error") and bool(rag_result.get("answer"))
    if sql_result and sql_result.get("error"):
        limitations.append(f"SQL error: {sql_result['error']}")
    if rag_result and rag_result.get("error"):
        limitations.append(f"Document retrieval error: {rag_result['error']}")
    if not sql_ok and not rag_ok:
        limitations.append("No usable SQL or document evidence was available.")
    if sql_ok and not metrics:
        limitations.append("SQL rows were returned but no metrics were calculated.")
    if rag_ok and not rag_result.get("sources") and not rag_result.get("citations"):
        limitations.append("Document answer has no source or citation metadata.")
    if sql_ok and rag_ok:
        limitations.append("Quantitative (SQL) and qualitative (document) evidence are reported "
                           "separately; no causal link between them is established.")
    if ranking and isinstance(ranking, list) and ranked_by == "revenue":
        limitations.append(
            "Revenue rankings do not establish profit margins, stock availability, or causes "
            "of category performance."
        )
    limitations = list(dict.fromkeys(limitations))

    qualitative = []
    if rag_ok:
        qualitative.append(rag_result["answer"])

    summary_parts = []
    if findings:
        summary_parts.append("Quantitative: " + " ".join(findings[:3]))
    if qualitative:
        summary_parts.append("Qualitative (documents): " + qualitative[0])
    if not summary_parts:
        summary_parts.append("The available evidence was insufficient to answer the question.")
    if any("row limit" in x for x in limitations):
        summary_parts.append("Warning: the SQL result may be truncated; figures describe only "
                             "the returned rows, not the full dataset.")
    if limitations and (findings or qualitative):
        summary_parts.append(f"See limitations ({len(limitations)}).")

    recommendations = []
    if findings:
        recommendations.append("Review the calculated metrics above before acting; they cover "
                               "only the returned data.")
    if isinstance(ranking, list) and ranking:
        ranked_categories = [str(item["label"]) for item in ranking[:3]
                             if isinstance(item, dict) and isinstance(item.get("label"), str)]
        if ranked_categories and ranked_by == "revenue":
            categories = ", ".join(ranked_categories)
            recommendations.append(
                f"Prioritize a stock-availability, pricing, and margin review for "
                f"{categories}. This is a hypothesis to investigate; revenue rankings "
                "alone do not establish profitability or the causes of category performance."
            )
    if any("row limit" in x for x in limitations):
        recommendations.append("Re-run with a narrower or more aggregated query to avoid truncation.")
    if qualitative:
        recommendations.append("Validate the document-based observations against the cited sources.")
    if not recommendations:
        recommendations.append("Gather SQL or document evidence before making decisions.")

    return {
        "title": "Business Report",
        "executive_summary": " ".join(summary_parts),
        "key_metrics": metrics,
        "major_findings": {"quantitative": findings, "qualitative": qualitative},
        "supporting_evidence": {
            "sql_result": sql_result,
            "rag_sources": (rag_result or {}).get("sources", []),
            "rag_citations": (rag_result or {}).get("citations", []),
        },
        "recommendations": recommendations,
        "limitations": limitations,
    }
