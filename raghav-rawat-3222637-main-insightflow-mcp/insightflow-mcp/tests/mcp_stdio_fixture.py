"""Local test server used to verify real MCP stdio transport without external services."""

import asyncio

from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult, TextContent


server = FastMCP("InsightFlow MCP test fixture")
_arrived: set[str] = set()
_both_tools_arrived = asyncio.Event()


async def _wait_for_hybrid_calls(name: str, question: str) -> None:
    if question == "slow":
        await asyncio.sleep(3)
        return
    if question == "hybrid":
        _arrived.add(name)
        if len(_arrived) == 2:
            _both_tools_arrived.set()
        await asyncio.wait_for(_both_tools_arrived.wait(), timeout=5)


@server.tool(description="Return a safe SQL response.", structured_output=False)
async def ask_safe_sql_question(question: str) -> CallToolResult:
    await _wait_for_hybrid_calls("sql", question)
    body = {
        "question": question,
        "generated_sql": "SELECT 7 AS result",
        "columns": ["result"],
        "rows": [[7]],
        "row_limit": 100,
        "attempts": 1,
        "error": None,
        "error_category": None,
    }
    return CallToolResult(
        content=[TextContent(type="text", text="SQL result")],
        structuredContent=body,
    )


@server.tool(description="Return cited feedback evidence.", structured_output=False)
async def search_customer_feedback(question: str) -> CallToolResult:
    await _wait_for_hybrid_calls("rag", question)
    sources = [{
        "id": "fixture-review",
        "citation_id": "S1",
        "citation": "review:fixture",
        "text": "Delivery was prompt.",
        "metadata": {},
    }]
    citations = [{"citation_id": "S1", "citation": "review:fixture"}]
    body = {
        "question": question,
        "answer": "The review describes prompt delivery [S1].",
        "sources": sources,
        "citations": citations,
        "insufficient_evidence": False,
    }
    return CallToolResult(
        content=[TextContent(type="text", text="RAG result")],
        structuredContent=body,
    )


if __name__ == "__main__":
    server.run(transport="stdio")
