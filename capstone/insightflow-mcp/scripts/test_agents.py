"""Run the Phase 4 LangGraph supervisor against existing SQL and RAG services."""

import argparse
import json
import logging

from backend.agents.graph import run_workflow


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", help="Olist business question.")
    parser.add_argument("--max-steps", type=int, default=10, help="Maximum agent/action nodes.")
    parser.add_argument("--recursion-limit", type=int, default=12, help="LangGraph superstep budget.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        result = run_workflow(
            args.question, max_steps=args.max_steps, recursion_limit=args.recursion_limit
        )
    except ValueError as exc:
        print(f"Workflow configuration error: {exc}")
        return 1
    print(f"Question: {result.question}\nRoute: {result.route}")
    print("Plan:", json.dumps(result.plan, ensure_ascii=True))
    print("Agents executed:", " -> ".join(result.agents_executed) or "none")
    if result.sql:
        print("\nValidated SQL:\n" + result.sql)
        print("Columns:", ", ".join(result.sql_columns))
        for row in result.sql_rows[:10]:
            print(" | ".join(str(value) for value in row))
        print(f"Returned rows: {len(result.sql_rows)}; showing up to 10.")
    if result.rag_sources:
        print("\nRetrieved sources:")
        for source in result.rag_sources:
            print(
                f"  [{source.get('citation_id')}] {source.get('citation')} "
                f"(score={source.get('score')})"
            )
    if result.metrics:
        print("\nMetrics:", json.dumps(result.metrics, default=str, ensure_ascii=True))
    if result.report:
        readable_report = {
            key: value for key, value in result.report.items() if key != "supporting_evidence"
        }
        print("\nReport:", json.dumps(readable_report, default=str, ensure_ascii=True, indent=2))
        print("Supporting evidence is retained in the structured result; references shown above.")
    print("\nFinal answer:\n" + result.final_answer)
    print(f"\nPartial success: {result.partial_success}; steps: {result.step_count}")
    for error in result.errors:
        print(f"Error [{error['agent']}/{error['category']}]: {error['message']}")
    return 1 if result.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
