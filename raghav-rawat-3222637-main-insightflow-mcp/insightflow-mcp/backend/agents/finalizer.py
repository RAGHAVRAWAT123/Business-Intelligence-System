"""Assemble final answers from completed evidence without changing its meaning."""

from typing import Any

from backend.agents.state import WorkflowState
from backend.presentation import english_rows


def assemble_final_answer(state: WorkflowState) -> dict[str, Any]:
    route = state.get("route")
    plan = state.get("plan") or {}
    if route == "refusal":
        response = {
            "privacy": (
                "I can’t provide individual-level customer or identifying data. "
                "I can help with privacy-preserving aggregate results instead."
            ),
            "read_only": (
                "I can’t modify or delete business data. This service is read-only and "
                "can answer analytical questions without changing records."
            ),
        }.get(plan.get("refusal_kind"))
        return {
            "final_answer": response or "This request is not permitted by the service policy.",
            "partial_success": False,
            "pending_tasks": [],
        }
    if route == "clarification":
        return {
            "final_answer": plan.get("clarification_question") or (
                "Please clarify the business entity, metric, comparison, ranking criterion, "
                "or time period you want analyzed."
            ),
            "partial_success": False,
            "pending_tasks": [],
        }
    if route == "unsupported":
        return {
            "final_answer": (
                "I can help analyze the available Olist business data and retrieved customer "
                "review evidence. Please ask a question within that scope."
            ),
            "partial_success": False,
            "pending_tasks": [],
        }
    sql = state.get("sql_result")
    rag = state.get("rag_result")
    has_evidence = any(item and not item.get("error") for item in (sql, rag))
    policy_errors = {
        error.get("category") for error in state.get("errors", [])
        if error.get("agent") == "sql"
    }
    policy_notice = None
    if "privacy" in policy_errors:
        privacy_rule = (sql or {}).get("error")
        privacy_notices = {
            "Filtering by customer-linked identifiers or free text is prohibited.": (
                "This request filters on customer-linked identifiers or free-text fields, "
                "which are restricted. Ask for a privacy-safe aggregate without that filter."
            ),
            "Only aggregated metrics and privacy-reviewed dimensions may be returned.": (
                "Only aggregate metrics and approved business dimensions may be returned; "
                "individual-level or identifying fields are restricted."
            ),
            "Ungrouped queries must return aggregate metrics only.": (
                "Individual-level rows cannot be returned. Ask for an aggregate metric or "
                "an approved business-dimension summary."
            ),
            "Grouping by identifying or unapproved fields is prohibited.": (
                "This breakdown uses an identifying or unapproved field. Choose an approved "
                "business dimension for a privacy-safe aggregate."
            ),
            "Filtered or grouped results require HAVING COUNT(DISTINCT customer_unique_id) >= 10.": (
                "Filtered or grouped results are released only when each group includes at "
                "least 10 distinct customers. Broaden the cohort or use a less granular view."
            ),
        }
        policy_notice = privacy_notices.get(privacy_rule) or (
            "I can’t provide individual-level customer or identifying data. "
            "I can help with privacy-preserving aggregate results instead."
        )
    elif "read_only" in policy_errors:
        policy_notice = (
            "I can’t modify or delete business data. This service is read-only and "
            "can answer analytical questions without changing records."
        )
    elif "unsupported" in policy_errors:
        policy_notice = (
            "This request could not be answered from the available Olist business data."
        )
    if policy_notice and not has_evidence:
        return {
            "final_answer": policy_notice,
            "partial_success": False,
            "pending_tasks": [],
        }

    report = state.get("report_result")
    if report:
        summary = report.get("executive_summary") or (
            "The report is based only on evidence available for this request."
        )
        sections = ["PARTIAL ANSWER"] if state.get("errors") else []
        sections.append("Executive summary:\n" + summary)
        report_findings = report.get("major_findings") or {}
        quantitative = list(report_findings.get("quantitative") or [])
        analytics = state.get("analytics_result") or {}
        quantitative.extend(analytics.get("findings") or [])
        quantitative = [
            value for value in dict.fromkeys(quantitative)
            if isinstance(value, str) and value.strip().casefold() not in summary.casefold()
        ]
        if quantitative:
            sections.append("Quantitative findings:\n" + "\n".join(
                f"- {value}" for value in quantitative
            ))
        for title, values in (
            ("Recommendations", report.get("recommendations", [])),
            ("Limitations", [
                *(report.get("limitations") or []),
                *(analytics.get("limitations") or []),
            ]),
        ):
            unique = []
            for value in values:
                if (
                    isinstance(value, str) and value.strip().casefold() not in summary.casefold()
                    and value not in unique
                ):
                    unique.append(value)
            if unique:
                sections.append(f"{title}:\n" + "\n".join(f"- {value}" for value in unique))
        if state.get("errors"):
            sections.extend(
                f"Missing/failed: {error['agent']} ({error['category']})."
                for error in state["errors"]
            )
        return {
            "final_answer": "\n\n".join(sections),
            "partial_success": bool(has_evidence and state.get("errors")),
            "pending_tasks": [],
        }

    analytics = state.get("analytics_result")
    sections = []
    if sql and not sql.get("error") and sql["columns"]:
        lines = [
            ", ".join(f"{name}={value}" for name, value in zip(sql["columns"], row))
            for row in english_rows(sql["columns"], sql["rows"][:10])
        ]
        sections.append(
            "Quantitative PostgreSQL results:\n"
            + ("\n".join(lines) if lines else "Query completed with no matching rows.")
            + f"\nReturned {sql['row_count']} rows (cap {sql['row_limit']}); "
            "displaying up to 10. These are query results, not an assumed population sample."
        )
        if sql["row_count"] >= sql["row_limit"]:
            sections.append("SQL row cap reached; completeness is not established.")
    if rag and not rag.get("error"):
        sections.append(
            "Qualitative retrieved evidence:\n" + rag["answer"]
            + "\nRetrieved feedback is not a population frequency estimate or evidence of causality."
        )
    if analytics:
        sections.extend(analytics.get("findings", []))
        sections.extend("Limitation: " + text for text in analytics.get("limitations", []))
    if state.get("report_result"):
        sections.append(state["report_result"]["executive_summary"])
    if policy_notice:
        sections.append(policy_notice)
    errors = state.get("errors", [])
    insufficient_rag = bool(
        rag and rag.get("error") == "Insufficient retrieved evidence."
    )
    if insufficient_rag:
        sections.append(
            "Retrieved reviews were not sufficient to support a grounded answer. "
            "No review-based conclusion was generated."
        )
    visible_errors = [
        error for error in errors
        if not (
            (error.get("agent") == "rag" and error.get("category") == "insufficient")
            or (
                error.get("agent") == "sql"
                and error.get("category") in {"privacy", "read_only", "unsupported"}
            )
        )
    ]
    evidence_success = any(item and not item.get("error") for item in (sql, rag))
    if visible_errors:
        sections.insert(0, "PARTIAL ANSWER" if evidence_success else "NO COMPLETE ANSWER")
        sections.extend(
            f"Missing/failed: {error['agent']} ({error['category']})."
            for error in visible_errors
        )
    elif insufficient_rag and not evidence_success:
        sections.insert(0, "No supported answer")
    if not sections:
        sections = ["No supported evidence is available for this question."]
    return {
        "final_answer": "\n\n".join(sections),
        "partial_success": bool(evidence_success and errors),
        "pending_tasks": [],
    }
