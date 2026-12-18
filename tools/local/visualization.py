"""Charts with matplotlib (headless 'Agg' backend), saved as PNG in outputs/charts. Reference: agno visualization.py."""

from __future__ import annotations

import re
from datetime import datetime

from config.settings import get_settings
from core.exceptions import ToolError
from core.permissions import safe_path
from core.tool_registry import agent_tool
from tools.local.data_analysis import load_table


def _save(fig, title: str) -> str:
    name = f"{datetime.now():%Y%m%d-%H%M%S}-" + re.sub(r"[^\w\-]+", "-", title.lower()).strip("-")[:50] + ".png"
    out = safe_path(get_settings().outputs_dir / "charts" / name, write=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    return str(out)


@agent_tool(category="local", provider="matplotlib", tags=["chart", "plot", "graph", "visualize", "histogram",
            "scatter", "bar", "line", "boxplot"], dependencies=["matplotlib", "pandas"], requires_network=False,
            writes_local=True)
def create_chart(path: str, chart_type: str, x: str = "", y: str = "", group_by: str = "", title: str = "") -> str:
    """Draws a chart from a CSV/Excel/JSON table and saves it as PNG in outputs/charts.

    Args:
        path: Table path inside the allowed folders.
        chart_type: 'line', 'bar', 'scatter', 'histogram' or 'box'.
        x: Column for the x axis (line/bar/scatter), or the grouping column for 'box'.
        y: Comma-separated column(s) for the y axis, or the value column for 'histogram'/'box'.
        group_by: Optional column; draws one series per group (line/scatter).
        title: Chart title.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = load_table(path)
    ys = [c.strip() for c in y.split(",") if c.strip()]
    for col in [x, group_by, *ys]:
        if col and col not in df.columns:
            raise ToolError(f"Unknown column '{col}'. Available: {list(df.columns)}")
    kind = chart_type.lower()
    fig, ax = plt.subplots(figsize=(8, 5))
    if kind in ("line", "scatter"):
        if not x or not ys:
            raise ToolError("line/scatter need x and y.")
        groups = df.groupby(group_by) if group_by else [("", df)]
        for name, part in groups:
            for col in ys:
                label = f"{name} {col}".strip() if group_by or len(ys) > 1 else col
                part = part.sort_values(x)
                (ax.plot if kind == "line" else ax.scatter)(part[x], part[col], label=label,
                                                            **({"marker": "o", "markersize": 3} if kind == "line" else {"s": 12}))
        ax.set_xlabel(x)
        ax.set_ylabel(", ".join(ys))
        ax.legend()
    elif kind == "bar":
        if not x or not ys:
            raise ToolError("bar needs x and y.")
        df.groupby(x)[ys].mean().plot.bar(ax=ax)
        ax.set_ylabel("mean of " + ", ".join(ys))
    elif kind == "histogram":
        for col in ys or [c for c in df.select_dtypes("number").columns[:3]]:
            ax.hist(df[col].dropna(), bins=30, alpha=0.6, label=col)
        ax.legend()
    elif kind == "box":
        col = ys[0] if ys else df.select_dtypes("number").columns[0]
        if x:
            names, data = zip(*[(str(k), g[col].dropna()) for k, g in df.groupby(x)])
            ax.boxplot(data, tick_labels=names)
            ax.set_xlabel(x)
        else:
            ax.boxplot(df[col].dropna())
        ax.set_ylabel(col)
    else:
        raise ToolError("chart_type must be line, bar, scatter, histogram or box.")
    ax.set_title(title or f"{kind} of {', '.join(ys)}")
    ax.grid(alpha=0.3)
    out = _save(fig, title or kind)
    plt.close(fig)
    return f"Chart saved to {out}"


@agent_tool(category="local", provider="matplotlib", tags=["chart", "plot", "numbers", "visualize", "bar", "line"],
            dependencies=["matplotlib"], requires_network=False, writes_local=True)
def plot_values(labels: str, values: str, chart_type: str = "bar", title: str = "", y_label: str = "") -> str:
    """Draws a quick bar or line chart from numbers you already have (no file needed) and saves it as PNG.

    Args:
        labels: Comma-separated labels, e.g. 'nnU-Net,MedNeXt,SwinUNETR'.
        values: Comma-separated numbers in the same order, e.g. '0.89,0.90,0.87'.
        chart_type: 'bar' or 'line'.
        title: Chart title.
        y_label: Label of the y axis, e.g. 'Dice'.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [l.strip() for l in labels.split(",")]
    try:
        nums = [float(v) for v in values.split(",")]
    except ValueError as e:
        raise ToolError(f"values must be numbers: {e}") from e
    if len(names) != len(nums):
        raise ToolError(f"{len(names)} labels but {len(nums)} values.")
    fig, ax = plt.subplots(figsize=(7, 4))
    if chart_type == "line":
        ax.plot(names, nums, marker="o")
    else:
        bars = ax.bar(names, nums, color="#4f8fd6")
        ax.bar_label(bars, fmt="%.3g")
    ax.set_title(title)
    ax.set_ylabel(y_label)
    ax.grid(axis="y", alpha=0.3)
    out = _save(fig, title or "values")
    plt.close(fig)
    return f"Chart saved to {out}"
