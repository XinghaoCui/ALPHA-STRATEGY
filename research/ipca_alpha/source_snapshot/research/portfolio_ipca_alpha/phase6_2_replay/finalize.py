"""Summarize inspected replay evidence without promoting an unavailable capital NAV."""
import argparse
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from replay import ROOT, RUNS, load, save, sha, verify


def main(out):
    assert Path.cwd().resolve() == ROOT and out.parent == RUNS
    protected = load(out / "protected_inputs.json")
    verify(protected)
    probe = load(out / "functional_probe.json") if (out / "functional_probe.json").exists() else None
    monthly = load(out / "monthly_replay_status.json") if (out / "monthly_replay_status.json").exists() else None
    derived = load(out / "derived_status.json") if (out / "derived_status.json").exists() else None
    sessions = load(out / "session_order_checks.json") if (out / "session_order_checks.json").exists() else None
    daily = load(out / "daily_trading_checks.json") if (out / "daily_trading_checks.json").exists() else None
    executions = {}
    for name in ("04_executed_positions.parquet", "marked_positions_component_books.parquet"):
        if (out / name).is_file():
            try:
                executions[name] = pq.ParquetFile(out / name).metadata.num_rows
            except Exception:
                executions[name] = None
    monthly_pass = 0
    if monthly:
        r = pd.read_csv(out / "06_monthly_reconciliation.csv")
        monthly_pass = int(r.groupby("formation_date")["pass"].all().sum())
    qualifier = ("FUNCTIONALLY_VALIDATED_ON_STRATEGY_USED_SAMPLE"
                 if monthly and monthly["failed"] == 0 and sessions and sessions["within_frozen_tolerance"] == 131
                 and daily and daily["months_passed"] == 131 else "UNVERIFIED")
    scope = [
        ("A 项目隔离", "PASS", f"执行前后 {len(protected):,} 项保护哈希"),
        ("B 数据功能验证", "PASS" if qualifier.startswith("FUNCTIONALLY") else "PARTIAL" if probe else "BLOCKED", qualifier),
        ("C 冻结策略重放", "PASS" if monthly and monthly["failed"] == 0 else "PARTIAL" if monthly or executions else "BLOCKED",
         "观察副本与 P01/P03/P04 对账为准"),
        ("D 模拟成交与持仓", "PARTIAL" if executions else "BLOCKED",
         f"{executions.get('04_executed_positions.parquet', 0):,} 条腿账成交观察、"
         f"{executions.get('marked_positions_component_books.parquet', 0):,} 条标记观察。"
         f"净订单费对账 {sessions['within_frozen_tolerance'] if sessions else 0}/131 月。"
         "经纪商股数与完整资本估值未提供"),
        ("E 逐日资本损益", "PARTIAL" if derived else "BLOCKED",
         f"股票、对冲、carry 和净订单费的日汇总对账 {daily['months_passed'] if daily else 0}/131 月。"
         "组合资本资金计提时钟仍缺"),
        ("F 月度资本对账", "PASS" if monthly and monthly_pass == 131 else "PARTIAL" if monthly else "NOT RUN",
         f"全部冻结指标通过的形成月 {monthly_pass}/131"),
        ("G 共同窗口收益", "BLOCKED", "0 个合格的完整端点窗口。2025-12 无冻结因子"),
        ("H Panel A 持仓映射", "PARTIAL" if derived else "NOT RUN",
         "仅股票腿账的覆盖诊断，尚未验证组合净额化及完整会话时钟"),
        ("I 可复现性", "PASS", "原输入哈希、只读捕获修改和产物清单"),
    ]
    data = pd.DataFrame(scope, columns=["item","status","evidence"])
    data.to_csv(out / "acceptance.csv", index=False)
    pd.DataFrame([
        ("historical_input_identity", "CRSP 原运行二进制版本未经认证", qualifier),
        ("session_netting", "开盘、收盘净订单和费用按冻结账本重建", "PASS" if sessions and sessions["within_frozen_tolerance"]==131 else "PARTIAL"),
        ("capital_accrual", "原 P03 以月度水平记录费用及利息，缺首日与末日会话资金计提", "BLOCKED"),
        ("2025-12", "无冻结因子，窗口不得外推", "BLOCKED"),
        ("unmatched_equities", "未匹配特征和个股 Alpha 保持缺失", "PARTIAL" if derived else "NOT RUN"),
    ], columns=["item","reason","status"]).to_csv(out / "10_unresolved_items.csv",index=False)
    def note(name, text):
        with (out / name).open("x", encoding="utf-8") as f:
            f.write(text.strip()+"\n")
    note("02_crsp_functional_validation.md", f"""# CRSP 功能验证

使用 Phase 6.1 已归档的 28 列候选文件，未做重新下载。小样本读取与证券日键检查：{probe}。
原策略范围必须包含横截面股票池排名及暖机，否则无法重现原权重。实际数据使用限制为冻结构造所要求的日历及列。判定为 **{qualifier}**。文件身份仍无逐字节历史认证。
""")
    if derived:
        mapped = derived["mapped_rows"]/derived["eligible_candidate_rows"]
        abs_cover = derived["matched_abs_weight"]/derived["candidate_abs_weight"]
        coverage = (f"股票腿账的持有观察匹配为 {derived['mapped_rows']:,} / {derived['eligible_candidate_rows']:,}"
                    f"（{mapped:.2%}），绝对签名权重覆盖 {abs_cover:.2%}。"
                    f"不同 PERMNO 中至少一次匹配 {derived['ever_mapped_permnos']:,} / {derived['unique_permnos']:,}。"
                    "各腿、月份及多空侧保留唯一证券和持有记录两种计数、签名权重与绝对权重。"
                    "净权重接近零时该比率留空。交易时点与匹配键的状态分列。")
    else:
        coverage = "尚未生成可验收的实际股票腿账映射。"
    note("09_mapping_coverage_report.md", f"""# Panel A 覆盖诊断

{coverage}

映射权重来自实际模拟股票腿账，乘月度实际配置及 Core 的缩放。此证据为组合股票敞口预审。保留未匹配日期与证券，排除合成期货和现金。个股特征 Alpha 列只用于覆盖诊断，使用同一 A-K5 Unrestricted Gamma_alpha。冻结 Restricted 无特征截距。没有汇总或估计最终组合 Alpha。
""")
    display = "\n".join(f"| {label} | {status} | {evidence} |" for label,status,evidence in scope)
    note("PHASE6_2_FINAL_REPORT.md", f"""# Phase 6.2 五腿组合复现验收

**正式共同收益窗口为 0 个。固定 Beta 及动态组合 Alpha 均需等待。** 冻结 PB 将现金利息、卖空所得、保证金、融资、借券及展期记为月度计算，源算法缺生成完整收盘后组合资本 NAV 的会话计提规则。未经核验的日内分配不能改变原经济定义。130 个因子与 RF 的日历仍可复用，末月无冻结因子。

| 项目 | 状态 | 证据 |
| --- | --- | --- |
{display}

模拟成交和估值包括腿账与逐会话合成组合净订单。Small 新仓开盘至收盘和旧仓隔夜可分别恢复，原数据缺失标记单独保留。日度股票及合成对冲损益、跨月 carry 和净订单费用合计已对回 P03 纯交易损益。月度资金项本身逐项复现。日内资本计提未定义，最终资本净值仍缺。

月度核验 {monthly['comparisons'] if monthly else 0:,} 项，失败 {monthly['failed'] if monthly else '未运行'}。日度交易损益 {daily['days'] if daily else 0:,} 日，聚合对月度最大绝对差 {daily['max_abs_error'] if daily else '未运行'}。开盘与收盘净订单手续费的逐月最大绝对差 {sessions['max_abs_order_cost_error'] if sessions else '未运行'}。

{coverage}

后续优先确认 PB 资本计提和费用在收盘执行端点如何记账，再复核日度总净值和 P03 月合计。保留历史 Gate D FAIL。未运行 Phase 7、8 或 9。

[隔离与来源](01_source_inventory.md) · [架构](03_strategy_replay_architecture.md) · [交易损益对账](daily_trading_monthly_reconciliation.csv) · [净额化成本对账](session_cost_reconciliation.csv) · [覆盖](09_mapping_coverage_report.md) · [阻断表](10_unresolved_items.csv)
""")
    verify(protected)
    source = Path(__file__).parent
    save(out / "reproducibility_manifest.json", {
        "historical_gate_D": "FAIL", "protected_file_count": len(protected),
        "source_validation": qualifier, "monthly_reconciliation_months": monthly_pass,
        "certified_common_window_count": 0, "scripts": {p.name: sha(p) for p in sorted(source.glob("*.py"))},
        "outputs": [{"path": p.name,"sha256":sha(p)} for p in sorted(out.iterdir())
                    if p.is_file() and p.name != "reproducibility_manifest.json"],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out.resolve())
