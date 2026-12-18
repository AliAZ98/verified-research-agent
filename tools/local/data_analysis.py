"""Data analysis with pandas and NumPy: dataset summaries, statistics with confidence intervals, group-by
aggregations and paired comparisons (e.g. two models evaluated on the same cases). Reference: agno pandas.py."""

from __future__ import annotations

import math
import statistics

from core.exceptions import ToolError
from core.permissions import safe_path
from core.tool_registry import agent_tool
from tools._util import cut


def load_table(path: str):
    import pandas as pd

    file = safe_path(path)
    suffix = file.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(file)
    if suffix == ".json":
        return pd.read_json(file)
    if suffix == ".parquet":
        return pd.read_parquet(file)
    return pd.read_csv(file, sep=None, engine="python")


def _numbers(values: str) -> list[float]:
    try:
        return [float(v) for v in values.replace(";", ",").replace("\n", ",").split(",") if v.strip()]
    except ValueError as e:
        raise ToolError(f"Could not read numbers from '{values[:80]}': {e}") from e


def _t_critical(df: int) -> float:
    try:
        from scipy import stats

        return float(stats.t.ppf(0.975, df))
    except ImportError:  # normal approximation, close enough above ~30 samples
        return 1.96 if df > 30 else {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 10: 2.23, 20: 2.09, 30: 2.04}.get(
            df, 2.2)


@agent_tool(category="local", provider="pandas", tags=["data", "statistics", "describe", "summary", "csv",
            "dataframe"], dependencies=["pandas"], requires_network=False)
def describe_dataframe(path: str, columns: str = "") -> str:
    """Summary statistics of a CSV/Excel/JSON/Parquet table: count, mean, std, min, quartiles, max for numeric
    columns; unique values and the most frequent value for text columns; missing values.

    Args:
        path: Table path inside the allowed folders.
        columns: Optional comma-separated column names to restrict the summary.
    """
    df = load_table(path)
    if columns:
        wanted = [c.strip() for c in columns.split(",")]
        missing = [c for c in wanted if c not in df.columns]
        if missing:
            raise ToolError(f"Unknown columns {missing}. Available: {list(df.columns)}")
        df = df[wanted]
    out = [f"{df.shape[0]} rows x {df.shape[1]} columns; missing values per column: "
           f"{df.isna().sum().to_dict()}"]
    num = df.select_dtypes("number")
    if not num.empty:
        out.append("Numeric columns:\n" + num.describe().T.round(4).to_string())
    text = df.select_dtypes(exclude="number")
    if not text.empty:
        out.append("Other columns:\n" + text.describe().T.to_string())
    return cut("\n\n".join(out), 10000)


@agent_tool(category="local", provider="python statistics", tags=["statistics", "mean", "std", "confidence interval",
            "numbers", "math"], requires_network=False)
def compute_statistics(values: str) -> str:
    """Computes descriptive statistics for a list of numbers: n, mean, standard deviation, standard error, 95%
    confidence interval of the mean, median, min, max, and quartiles.

    Args:
        values: Comma-separated numbers, e.g. '0.81, 0.79, 0.84, 0.80'.
    """
    xs = _numbers(values)
    if len(xs) < 2:
        raise ToolError("Give at least two numbers.")
    n, mean, sd = len(xs), statistics.mean(xs), statistics.stdev(xs)
    se = sd / math.sqrt(n)
    t = _t_critical(n - 1)
    q = statistics.quantiles(xs, n=4)
    return (f"n={n}, mean={mean:.6g}, std={sd:.6g} (sample), SE={se:.6g}, 95% CI of mean=[{mean - t * se:.6g}, "
            f"{mean + t * se:.6g}], median={statistics.median(xs):.6g}, min={min(xs):.6g}, max={max(xs):.6g}, "
            f"Q1={q[0]:.6g}, Q3={q[2]:.6g}")


@agent_tool(category="local", provider="numpy", tags=["statistics", "paired", "t-test", "compare", "models",
            "significance", "wilcoxon"], dependencies=["numpy"], requires_network=False)
def paired_comparison(values_a: str, values_b: str) -> str:
    """Compares two paired lists of scores (e.g. Dice of model A and model B on the same test cases): mean
    difference, its 95% CI, paired t-test, and Wilcoxon signed-rank test when SciPy is installed.

    Args:
        values_a: Comma-separated scores of method A.
        values_b: Comma-separated scores of method B, in the same order.
    """
    import numpy as np

    a, b = np.array(_numbers(values_a)), np.array(_numbers(values_b))
    if len(a) != len(b) or len(a) < 3:
        raise ToolError("Both lists need the same length (at least 3).")
    d = a - b
    mean, sd = d.mean(), d.std(ddof=1)
    se = sd / math.sqrt(len(d))
    t_stat = mean / se if se else float("inf")
    tc = _t_critical(len(d) - 1)
    lines = [f"n={len(d)} pairs; mean A={a.mean():.4f}, mean B={b.mean():.4f}; mean difference A-B={mean:.4f} "
             f"(95% CI [{mean - tc * se:.4f}, {mean + tc * se:.4f}]); A better in {(d > 0).sum()} of {len(d)} cases",
             f"paired t statistic={t_stat:.3f} (df={len(d) - 1})"]
    try:
        from scipy import stats

        lines.append(f"paired t-test p={stats.ttest_rel(a, b).pvalue:.4g}; Wilcoxon signed-rank "
                     f"p={stats.wilcoxon(a, b).pvalue:.4g}")
    except ImportError:
        lines.append("Install scipy for p-values (pip install scipy).")
    except ValueError as e:
        lines.append(f"Wilcoxon not computed: {e}")
    return "\n".join(lines)


@agent_tool(category="local", provider="pandas", tags=["data", "groupby", "aggregate", "filter", "pivot", "query",
            "dataframe"], dependencies=["pandas"], requires_network=False)
def aggregate_table(path: str, group_by: str, value_columns: str, functions: str = "mean,std,count",
                    filter_query: str = "") -> str:
    """Groups a table and aggregates columns, optionally after filtering rows, e.g. mean Dice per model and dataset.

    Args:
        path: Table path inside the allowed folders.
        group_by: Comma-separated grouping columns, e.g. 'model,dataset'.
        value_columns: Comma-separated numeric columns to aggregate, e.g. 'dice,hd95'.
        functions: Comma-separated aggregations: mean, std, median, min, max, count, sum.
        filter_query: Optional pandas query to filter rows first, e.g. "split == 'test' and epoch >= 50".
    """
    df = load_table(path)
    if filter_query:
        try:
            df = df.query(filter_query, engine="python")
        except Exception as e:
            raise ToolError(f"Invalid filter_query: {e}") from e
    groups = [c.strip() for c in group_by.split(",") if c.strip()]
    values = [c.strip() for c in value_columns.split(",") if c.strip()]
    funcs = [f.strip() for f in functions.split(",") if f.strip()]
    unknown = [c for c in groups + values if c not in df.columns]
    if unknown:
        raise ToolError(f"Unknown columns {unknown}. Available: {list(df.columns)}")
    table = df.groupby(groups)[values].agg(funcs).round(4)
    return cut(f"{len(df)} rows after filtering\n{table.to_string()}", 10000)
