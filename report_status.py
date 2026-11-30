"""Identify historical snapshots when a report predates its generating code."""
from datetime import datetime
import pandas as pd


def risk_window(results):
    """Resolve the exact common holding months and comparison rows."""
    stats = pd.read_csv(results / "riskparity_baseline_stats.csv")
    series = pd.read_csv(results / "riskparity_baseline_series.csv", index_col=0, parse_dates=True)
    new = stats["窗"].eq("热身后共同评估窗").any()
    label = "热身后共同评估窗" if new else "2015+OOS"
    prior_name = "原先验配权_统一账本" if new else "旧固定先验"
    rows = stats.loc[stats["窗"].eq(label)].set_index("策略", verify_integrity=True)
    wanted = ["风险平价iv(新基线)", "风险平价erc(备选)", prior_name]
    rows = rows.loc[wanted].reset_index()
    common = series[["风险平价iv", "风险平价erc", prior_name]].dropna().index.sort_values()
    if not new:
        common = common[common >= pd.Timestamp("2015-01-01")]
    if common.empty or not common.is_unique or not rows["月数"].eq(len(common)).all():
        raise ValueError("Risk statistics and series disagree on the common evaluation window")
    if new:
        for col, bound in [("开始月", common.min()), ("结束月", common.max())]:
            if not pd.to_datetime(rows[col]).eq(bound).all():
                raise ValueError(f"Risk statistics and series disagree on {col}")
    first, last = common[[0, -1]].to_period("M") + 1
    period = f"实现月份 {first} 至 {last}（{len(common)} 个月）"
    return rows, prior_name, period


def report_status(results, producers, filenames):
    sources = [results.parent / (name + ".py") for name in producers]
    artifacts = [results / name for name in filenames]
    if any(not path.is_file() for path in artifacts):
        return "部分结果文件缺失"
    oldest = min(path.stat().st_mtime for path in artifacts)
    date = datetime.fromtimestamp(oldest).strftime("%Y-%m-%d")
    if oldest < max(path.stat().st_mtime for path in sources):
        return f"历史快照（输入最早更新于 {date}）；代码已修改，待重算。"
    return f"输入 CSV 最早更新时间 {date}；按各表所列样本窗口解读。"
