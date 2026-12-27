"""Run a guarded standalone Olist business question through Groq and PostgreSQL."""

import argparse
import logging

from backend.agents.sql_agent import answer_sql_question


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", help="Natural-language Olist business question.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    response = answer_sql_question(args.question)
    print(f"Question: {response.question}")
    print(f"Attempts: {response.attempts}")
    if response.generated_sql:
        print(f"\nSQL (canonical after successful validation):\n{response.generated_sql}")
    if response.error:
        print(f"\nError [{response.error_category}]: {response.error}")
        return 1
    result = response.result
    if result is None:
        print("Error: no execution result was returned.")
        return 1
    cells = [[str(value) if value is not None else "NULL" for value in row] for row in result.rows]
    widths = [
        max(len(column), *(len(row[i]) for row in cells)) if cells else len(column)
        for i, column in enumerate(result.columns)
    ]
    print("\n" + " | ".join(column.ljust(width) for column, width in zip(result.columns, widths)))
    print("-+-".join("-" * width for width in widths))
    for row in cells:
        print(" | ".join(cell.ljust(width) for cell, width in zip(row, widths)))
    print(f"\n{len(result.rows)} row(s); maximum {result.row_limit}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
