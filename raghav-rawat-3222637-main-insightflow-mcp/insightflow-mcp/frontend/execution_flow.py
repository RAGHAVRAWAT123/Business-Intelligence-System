"""Render a traceable workflow response as a small Plotly flowchart."""

from plotly.graph_objects import Figure, Scatter

from frontend.contracts import Workflow


_COLORS = {
    "Executed": "#2e7d32",
    "Failed": "#c62828",
    "Planned": "#ef6c00",
}


def execution_flow(result: Workflow) -> tuple[Figure, list[str]] | None:
    plan = result.plan
    activities = result.activity_log
    if (
        result.route in {"unsupported", "clarification", "refusal"} or not isinstance(plan, dict)
        or plan.get("route") != result.route or not activities
        or not any(item.agent == "supervisor" for item in activities)
    ):
        return None

    sql = bool(plan.get("sql_task"))
    rag = bool(plan.get("rag_task"))
    analytics = bool(plan.get("analytics"))
    report = bool(plan.get("report"))
    if not (sql or rag):
        return None

    errors = {item.agent for item in result.errors}
    activity_status = {}
    for item in activities:
        activity_status[item.agent] = (
            "Failed" if not item.success or item.agent in errors else "Executed"
        )

    statuses = {
        "Supervisor": activity_status.get("supervisor", "Planned"),
        "SQL": activity_status.get("sql", "Planned") if sql else "Skipped",
        "RAG": activity_status.get("rag", "Planned") if rag else "Skipped",
        "Join": activity_status.get("join", "Planned"),
        "Analytics": activity_status.get("analytics", "Planned") if analytics else "Skipped",
        "Report": activity_status.get("report", "Planned") if report else "Skipped",
        "Finalize": activity_status.get("finalize", "Planned"),
    }

    nodes = [("Supervisor", 0.0, 0.0)]
    edges = []
    if sql and rag:
        nodes.extend([("SQL", 1.0, 0.5), ("RAG", 1.0, -0.5), ("Join", 2.0, 0.0)])
        edges.extend([("Supervisor", "SQL"), ("Supervisor", "RAG"), ("SQL", "Join"), ("RAG", "Join")])
        previous, x_position = "Join", 3.0
    else:
        branch = "SQL" if sql else "RAG"
        nodes.append((branch, 1.0, 0.0))
        edges.append(("Supervisor", branch))
        previous, x_position = branch, 2.0

    for name, selected in (("Analytics", analytics), ("Report", report)):
        if selected:
            nodes.append((name, x_position, 0.0))
            edges.append((previous, name))
            previous = name
            x_position += 1.0
    nodes.append(("Finalize", x_position, 0.0))
    edges.append((previous, "Finalize"))

    positions = {name: (x, y) for name, x, y in nodes}
    figure = Figure()
    for start, end in edges:
        x0, y0 = positions[start]
        x1, y1 = positions[end]
        figure.add_annotation(
            x=x1 - 0.12, y=y1, ax=x0 + 0.12, ay=y0, xref="x", yref="y",
            axref="x", ayref="y", showarrow=True, arrowhead=2, arrowsize=1,
            arrowwidth=1.5, arrowcolor="#607d8b",
        )

    figure.add_trace(Scatter(
        x=[x for _, x, _ in nodes],
        y=[y for _, _, y in nodes],
        mode="markers+text",
        text=[f"{name}<br>{statuses[name]}" for name, _, _ in nodes],
        textposition="middle center",
        textfont={"size": 11, "color": "white"},
        marker={
            "symbol": "square", "size": 54,
            "color": [_COLORS[statuses[name]] for name, _, _ in nodes],
            "line": {"color": "white", "width": 1},
        },
        hovertemplate="%{text}<extra></extra>",
    ))
    figure.update_layout(
        height=250, margin={"l": 20, "r": 20, "t": 15, "b": 15},
        xaxis={"visible": False, "range": [-0.5, x_position + 0.5]},
        yaxis={"visible": False, "range": [-1.0, 1.0]},
        showlegend=False, plot_bgcolor="white", paper_bgcolor="white",
    )
    skipped = [name for name in ("SQL", "RAG", "Analytics", "Report")
               if statuses[name] == "Skipped"]
    return figure, skipped
