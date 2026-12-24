"""One-minute windows in pandas: the reference that the Spark job is checked against."""

import pandas as pd

from telemetry_rca.config import METRICS, STATS, WINDOW_S


def metric_windows(metrics: pd.DataFrame, window_s: int = WINDOW_S) -> pd.DataFrame:
    """Mean, max and sample standard deviation per service, minute and metric."""
    start = (metrics["ts"] // window_s * window_s).rename("ts")
    stats = metrics.groupby([metrics["entity"], start, metrics["metric"]])["value"].agg(list(STATS))
    wide = stats.unstack("metric")
    wide.columns = [f"{metric}_{stat}" for stat, metric in wide.columns]
    names = [f"{m}_{s}" for m in METRICS for s in STATS if f"{m}_{s}" in wide]
    return wide[names].reset_index()


def log_windows(logs: pd.DataFrame, window_s: int = WINDOW_S) -> pd.DataFrame:
    """Number of log events per service, minute and message template."""
    start = (logs["ts"] // window_s * window_s).rename("ts")
    keys = [logs["entity"], start, logs["template_id"], logs["level"], logs["message"]]
    return logs.groupby(keys).size().rename("count").reset_index()
