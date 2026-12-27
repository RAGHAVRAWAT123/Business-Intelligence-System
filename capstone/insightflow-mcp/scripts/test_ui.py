"""Optional HTTP-only live smoke checks; never runs as part of offline pytest."""

import argparse
from dataclasses import replace

from frontend.api_client import APIClient, APIClientError
from frontend.config import get_ui_settings
from frontend.contracts import RAGResult, SQLResult


QUESTIONS = [
    ("sql", "Which five customer states have the most orders?"),
    ("rag", "What delivery-related complaints appear in customer reviews?"),
    ("query", "Calculate month-over-month revenue growth for delivered orders."),
    ("query", "Compare the highest-revenue product categories with customer feedback and produce a business report."),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend-url", help="Override configured HTTP(S) backend origin.")
    args = parser.parse_args()
    settings = get_ui_settings()
    if args.backend_url:
        settings = replace(settings, backend_url=args.backend_url)
    client = APIClient(settings)
    failed = 0
    try:
        status = client.status()
        print(f"Readiness: {'PASS' if status.ready else 'FAIL'}; checks={status.checks}")
        if not status.ready:
            print(status.message)
            return 1
        for index, (mode, question) in enumerate(QUESTIONS, 1):
            try:
                reply = client.ask(mode, question)
                result = reply.result
                if isinstance(result, SQLResult):
                    ok = bool(result.rows) and not result.error
                    details = f"rows={len(result.rows)} columns={result.columns}"
                    print(f"SQL: {result.generated_sql}")
                    print(f"Rows: {result.rows}")
                elif isinstance(result, RAGResult):
                    ids = {source.citation_id for source in result.sources}
                    ok = bool(result.citations) and not result.insufficient_evidence and all(
                        citation.citation_id in ids for citation in result.citations
                    )
                    details = f"sources={len(result.sources)} citations={len(result.citations)}"
                else:
                    ids = {source.citation_id for source in result.rag_sources}
                    ok = not result.errors and not result.partial_success and bool(result.sql_rows)
                    if index == 3:
                        ok = ok and bool(result.metrics) and "analytics" in result.agents_executed
                    if index == 4:
                        ok = ok and bool(result.report) and bool(result.citations) and all(
                            citation.citation_id in ids for citation in result.citations
                        )
                    details = (f"route={result.route} agents={result.agents_executed} "
                               f"rows={len(result.sql_rows)} citations={len(result.citations)} "
                               f"partial={result.partial_success}")
                    for error in result.errors:
                        print(f"Agent error: {error.agent}/{error.category}")
                failed += not ok
                print(f"Workflow {index}: {'PASS' if ok else 'FAIL'}; {details}; elapsed={reply.elapsed_seconds:.2f}s")
            except APIClientError as exc:
                failed += 1
                print(f"Workflow {index}: FAIL; {exc.category}: {exc}")
        print(f"Smoke result: {'PASS' if failed == 0 else 'FAIL'}; failures={failed}")
        return 1 if failed else 0
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
