"""独立复核通过后，从同轮 out 发布全部中文对照和 SCORING.md。"""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT, OUT = HERE.parents[1], HERE / "out"
sys.path.insert(0, str(ROOT))
import compare_strategy as cs


# 每项依次说明图例、预期、改动和可能推翻解释的证据。
DESIGNS = {
    "financial": (
        "可复建财报修正",
        "若账面权益或上期分母有误，模型可能将会计口径差异当作低估或盈利改善。"
        "修正后，依赖这些字段的股票应更少因错误信号获得大仓位。",
        "沿用原训练日期和 K=9，仅替换可复建的财报输入，重新估计 18 项特征的 OLS、"
        "IPCA 共同风险和逐股特异方差 D。",
        "输入同时影响收益预测和风险估计。若净变化主要来自换手或预算，"
        "就不能归给估值预测。会计处理是否正确取决于原始记录，收益高低不能裁决。",
    ),
    "dynamic": (
        "逐月更新特异方差",
        "训练期后上市的股票可能共用同一个风险估计。若近期残差更能区分它们的风险，"
        "降低高波动股票的仓位应能缓和组合回撤。",
        "只更新 D，冻结修正版 OLS、载荷映射 Γ 和共同因子协方差。"
        "每期用当期截面暴露做最小二乘拟合，取过去 60 个已结算形成月的逐股残差。"
        "有效观测至少 12 期时，把样本方差向训练期截面中位数收缩，后者权重相当于 24 期。"
        "不足 12 期沿用原 D，月方差下限为 0.0025。",
        "若新的方差估计追随短期冲击，低估风险的股票可能集中获配。"
        "同时检查波动、回撤及双倍费率下的净增量，单看换手无法验证风险覆盖。",
    ),
    "once": (
        "2010 年一次重估",
        "若早期样本偶然放大某些股票特征的收益，增加部署前的观测有望减轻估计误差。",
        "2010 年 1 月按当时已结算的全部可用训练历史重估一次 OLS，随后冻结。",
        "新增历史也可能集中在危机阶段。若前后段效果反向，较长的初始样本未必更有代表性。",
    ),
    "expanding": (
        "逐年扩展 OLS",
        "若高盈利、低估值等股票的相对收益缓慢变化，逐年吸收新信息可能减少过时预测。",
        "自 2010 年起每年 1 月，使用从训练起点到决策时已结算的全部历史重估 OLS，年内固定。",
        "扩展样本保留早期观测，可能对结构变化反应过慢。检查后段夏普与换手，"
        "区分估计更稳定和交易费用下降。",
    ),
    "rolling60": (
        "逐年滚动 60 月",
        "若特征溢价会随融资环境改变，近期样本可能更能识别当前被低估的股票。",
        "自 2010 年起每年 1 月，只用当时最近 60 个已结算形成月重估 OLS，年内固定。",
        "移除旧数据也会放大抽样噪声。若优势依赖单一年份或在 20bp 消失，"
        "就很难归因于适应了新的收益规律。",
    ),
}

# 分组名称和假说来自预登记，具体字段以本次签名文件为准。
GROUPS = {
    "no_price": ("规模、动量与反转", "价格反应迟缓可能使趋势延续，但核心动量腿可能已获取相近收益。"),
    "no_value": ("估值", "市场可能过度惩罚暂时低迷的公司，低估值也可能补偿持续经营风险。"),
    "no_profit": ("盈利与应计质量", "投资者可能高估缺少现金支持的利润，分析师修正也可能已反映盈利质量。"),
    "no_invest": ("投资与研发", "市场可能高估扩张的回报，研发费用化也可能掩盖有价值的长期投资。"),
    "no_issue": ("股权发行与杠杆", "融资扩张可能预示股东回报被稀释，季度净发行腿也可能已捕捉该信息。"),
}

RULES = """每月末在 CRSP 交易所代码 1、2、3 中，要求原始价格绝对值至少 5 美元、复权收盘价和滞后市值有效，按滞后市值取前 3,000 只。

| 资金腿 | 目标及持有规则 |
|---|---|
| 核心动量 Core V2 | 跳过最近 21 日的 105 日日内动量与 52 周高点接近度合成。每月多最高十分组、空最低十分组，各侧等权。126 日估波，目标 12%，上限 1.5 倍，按 36 月市场 β 对冲 |
| 盈利预测 IBES6 | 只用形成日前快照。六个月上修广度严格高于第 80 分位做多、低于第 20 分位做空，每月各侧等权 |
| 净发行 | 季末按 252 个交易日内拆股调整股数的负对数变化排序，多最高十分组、空最低十分组，各侧等权，季中持仓漂移 |
| OLS + IPCA | 月度特征经截面缩尾和标准化。按月做带截距的横截面回归，取斜率均值预测相对收益。用协方差逆矩阵调整预测，正权重做多、负权重做空，绝对权重之和归一至 1 |

原四腿用 2001 年 7 月至 2006 年 11 月的 65 个形成月训练，冻结 18 项特征的 OLS 与 K=9 风险参数。月末特征变化仍会改变个股风险暴露。

各方案剔除 WQ40，分别建立 190 个月的独立腿净交易损益。预热 60 个月后，每半年按最近 36 个已实现月的波动率倒数分配全部预算。两档共用 10bp 风险历史，各自按单边 10bp、20bp 重放。下一交易日收盘合并同证券目标，与漂移库存净额成交，缺有效成交价保留旧仓，退市收益结算一次。"""

APPENDIX = """- **哪些信息当时可用？** 原版年报滞后六个月。原版研发缺失记零，其余缺失财务特征按截面中位数填补，价格特征不补。修正边界见[财报说明](../out/financial.json)。重述年报无法保证还原首次披露值，本次也不能声称完整复现同事的 S2。
- **何时可以用收益更新模型？** 只取决策时已结算的标签。2010 年 1 月至 2014 年 10 月形成的独立资金账户用于观察方向。四腿仍在预热，不能把单腿结果当成组合验证。
- **风险模型固定，预算也固定吗？** 目标变化会改变单腿波动、四腿预算和订单净额。预算表展示平均资本比例，不能直接读成风险份额。借券按档估算，实际可借量、冲击与容量仍待检验。
- **如何核验？** [四腿定义及文献第 4 条](../../../四腿交易策略完整说明.md) · [输入版本](../out/manifest.json) · [资金账户摘要](../out/summary.csv) · [市场及六因子归因](../out/attribution.csv) · [配对与 Holm](../out/pairs.csv) · [逐年剔除](../out/leave_year.csv) · [全组对照](../SCORING.md)"""


def designs(scope, winner, groups):
    cs.check(isinstance(scope, str) and scope.strip(), "财报修正范围缺失")
    cs.check(isinstance(winner, str) and re.fullmatch(r"k(?:0[1-9]|1[0-8])", winner),
             "选定的 K 须为 k01 至 k18")
    k = int(winner[1:])
    cases = dict(DESIGNS)
    cases["selected"] = (
        f"验证选择 K={k}",
        "共同风险维度过少可能遗漏股票间的共振，过多则可能放大噪声。"
        "用实际部署的收益预测方法选 K，可能改善分散效果。",
        "固定修正版 OLS，对 K=1 至 18 分别按原训练窗拟合 IPCA 风险层。"
        "用 2007 年 1 月至 2009 年 11 月已结算的 35 个形成月，"
        "选择独立单腿 PB 账户净总收益减同期 RF 后年化夏普最高的 K，并列取较小值。"
        f"[选择记录](../out/selection.json)确定为 **K={k}**，后续冻结。"
        + ("本次与修正版同为 K=9，选择规则没有改变模型。若月收益重合，差值回归的显著性不可估。"
           if k == 9 else ""),
        "在 35 期内从成功拟合且训练截面可识别的模型中取最大值容易高估表现。"
        "各 K 的收敛和失败记录见[拟合表](../out/fits.csv)。单腿最优也未必改善与其余三腿合并后的结果。"
        "全组 Holm 校正只覆盖预登记的组合比较，不能消除选 K 的短窗偏差。",
    )
    fields = []
    for spec, (name, hypothesis) in GROUPS.items():
        drop = groups[spec.removeprefix("no_")]
        cs.check(isinstance(drop, list) and drop and all(isinstance(c, str) and c.strip() for c in drop),
                 f"{spec} 的字段列表无效")
        fields.extend(drop)
        cases[spec] = (
            f"去掉{name}",
            hypothesis + "若该组提供独立的收益信息，删组后的净超额夏普应下降。",
            f"只从 OLS 移除{name}组中的 " + "、".join(f"‘{c}’" for c in drop)
            + f"，在原训练窗重新估计其余 {18-len(drop)} 项斜率。股票池与完整的 18 维 K=9 风险层保持不变。"
            "详见[实际分组](../out/groups.json)。",
            "重新拟合后，相关特征可能吸收部分预测信息。删组后夏普上升也可能来自降低估计噪声或减少交易。"
            "差值衡量该组在其余特征给定时的边际作用，不能解释为单个变量的因果效应。",
        )
    cs.check(len(fields) == len(set(fields)) == 18, "五组应无重叠地覆盖 18 项特征")
    return cases


def checked_pairs(pairs, edges):
    """按两端键核对整组配对及检验族，保留清单的展示顺序。"""
    index = pd.MultiIndex.from_tuples(
        [(old, new, mode, pf, period, block) for old, new in edges
         for mode in cs.audit.BPS for pf in cs.PORTS
         for period in cs.audit.PERIODS for block in cs.audit.BLOCKS],
        names=["ref", "spec", "mode", "portfolio", "period", "block"],
    )
    table = cs.audit.align(pairs, index, "预登记配对")
    cols = ["ds", "ds_lo", "ds_hi", "dc", "dc_lo", "dc_hi", "loo_count", "loo_positive"]
    cs.check(np.isfinite(table[cols]).all().all(), "配对指标缺失")
    primary = table.xs(("fixed", "v10", "full", 12), level=["mode", "portfolio", "period", "block"])
    cs.check(primary.p.between(0, 1).all() and table.holm.count() == len(edges), "主检验范围有误")
    p = primary.p.sort_values()
    adjusted = (p * np.arange(len(p), 0, -1)).cummax().clip(upper=1)
    cs.audit.compare("全部主比较统一 Holm", primary.holm, adjusted.reindex(primary.index))
    return table


def interval(row, key="ds"):
    scale = 100 if key == "dc" else 1
    value, lo, hi = (row[key+s] * scale for s in ("", "_lo", "_hi"))
    return f"{value:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def conclusion(pair, count):
    main = pair.loc["fixed", "v10", "full", 12]
    lines = [
        f"全期 10bp V10 夏普差的中心化双侧检验 p = {main.p:.5f}，"
        f"全部 {count} 项主比较统一 Holm 校正后 **p = {main.holm:.5f}**。"
        f"逐次剔除一个实现年，{int(main.loo_count)} 次中有 {int(main.loo_positive)} 次夏普差为正。",
        "",
        "| 配对情景 | 超额夏普差及 95% 区间 | 复合年化差及 95% 区间（百分点） |",
        "|---|---:|---:|",
    ]
    for label, key in [
        ("10bp V10 前 60 月", ("fixed", "v10", "early", 12)),
        ("10bp V10 后 70 月", ("fixed", "v10", "late", 12)),
        ("10bp V10 全期，6 月块", ("fixed", "v10", "full", 6)),
        ("10bp V10 全期，18 月块", ("fixed", "v10", "full", 18)),
        ("10bp V0 全期", ("fixed", "v0", "full", 12)),
        ("20bp V10 全期", ("stress", "v10", "full", 12)),
        ("20bp V0 全期", ("stress", "v0", "full", 12)),
    ]:
        row = pair.loc[key]
        lines.append(f"| {label} | {interval(row)} | {interval(row, 'dc')} |")
    lines.extend([
        "",
        "除注明外均用 12 月块，区间为逐项区间。前段从 2015 年 2 月至 2020 年 1 月，"
        "后段从 2020 年 2 月至 2025 年 11 月。2015 年以来均为反复观察的开发历史，"
        "只用于评价预定规则，不据此选参或切换正式四腿。",
    ])
    return "\n".join(lines)


def configuration(old, new, cases, scope, pair, stats, pre):
    label, idea, change, challenge = cases[new]
    left = "原四腿" if old == "four_iv" else cases[old][0]
    base = "原四腿使用原版财报输入。" if old == "four_iv" else (
        "两版均使用修正版财报。对照用原训练窗重估后冻结的 18 项 OLS 与 K=9 风险模型。"
    )
    if new in ("once", "expanding", "rolling60"):
        change += "只更新收益预测，保留修正版完整 K=9 风险层，含冻结的 D。"
    rules = f"{RULES}\n\n**财报修正范围**\n\n{scope}\n\n**本组差异**\n\n{base}{change}"
    u, v = (stats.loc[s, "fixed", "v10", "full"] for s in (old, new))
    early = ""
    if pre is not None:
        early = (f"在[部署初期的 58 期独立单腿账户](../out/pre_summary.csv)中，10bp 超额夏普从 "
                 f"{pre.at[old, 'sharpe']:.3f} 变为 {pre.at[new, 'sharpe']:.3f}。")
    mechanism = (
        "Kelly、Pruitt 和 Su（2019）提出用公司特征刻画风险暴露。两只股票预期收益相同，"
        "若其中一只与已有持仓同涨同跌，它获得的仓位可能更小。"
        f"\n\n{early}在四腿组合中，仓位变化会同时影响预算、风格和费用。"
        f"全期 10bp V10 年化波动变化 {(v.vol-u.vol)*100:+.3f} 个百分点，"
        f"月末最大回撤变化 {(v.mdd-u.mdd)*100:+.3f} 个百分点（正值表示变浅），"
        f"月均换手变化 {(v.turnover-u.turnover)*100:+.3f} 个百分点。"
    )
    limits = conclusion(pair, len(cases)) + (
        f"\n\n10bp V10 年化算术超额从 {u.excess_ann:.3%} 变为 {v.excess_ann:.3%}。"
        f"净复合年化减同期 RF 复合年化从 {100*u.geo_rf:+.3f} 变为 {100*v.geo_rf:+.3f} 个百分点，"
        f"减美国市场复合年化从 {100*u.geo_market:+.3f} 变为 {100*v.geo_market:+.3f} 个百分点。"
        "风险调整收益与跑赢全额持有市场是两个不同问题。"
    )
    return dict(old=old, new=new, old_label=left, new_label=label,
                title=f"{label}对四腿组合的影响", idea=f"{idea}\n\n{challenge}", rules=rules,
                mechanism=mechanism, limits=limits, appendix=APPENDIX)


def overview(configs, pairs, scope, extra_links):
    lines = [
        "# OLS 与 IPCA 对四腿组合的影响",
        "",
        "投资者可能对盈利质量、融资或价格趋势反应缓慢。OLS 用这些差异预测相对收益，"
        "IPCA 调整承担相似风险的仓位。提高估计精度可能有助于选股，也可能增加换手或放大短样本噪声。"
        "各报告先列预测和反例，再核对配对差、风险暴露与费用。",
        "",
        "## 本轮财报可复建的范围",
        "",
        scope,
        "",
        "## 预登记的全部对照",
        "",
        "按清单顺序列示 2015 年 2 月至 2025 年 11 月的 130 个共同实现月。"
        "V10 每月持有 90% 多空资金账户和 10% 美国市场。差值均为新减旧，夏普以同月 RF 为基准。"
        "删组后的负差值表示保留该组时夏普更高。",
        "",
        "| 新版及报告 | 对照 | 10bp 夏普差及 95% 区间 | 原始 p | Holm p | 10bp 复合年化差（百分点） | 20bp 夏普差 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for cfg in configs:
        old, new = cfg["old"], cfg["new"]
        main = pairs.loc[old, new, "fixed", "v10", "full", 12]
        stress = pairs.loc[old, new, "stress", "v10", "full", 12]
        lines.append(f"| [{cfg['new_label']}]({new}/REPORT.md) | {cfg['old_label']} | {interval(main)} | "
                     f"{main.p:.5f} | {main.holm:.5f} | {100*main.dc:+.3f} | {stress.ds:+.3f} |")
    lines.extend([
        "",
        f"主检验覆盖表中全部 {len(configs)} 项 10bp V10 超额夏普差。"
        "按月配对，12 月循环块重抽 5,000 次，双侧中心化 p 值统一做 Holm 校正。"
        "区间按单项列示。20bp、V0、分段、删年与六因子回归用于解释敏感性。"
        "2015 年以来为开发历史，不能据表选参。各项单独比较无法说明多项改动同时启用的效果。",
        "",
        "[预登记](PREREG.md) · [选择 K](out/selection.json) · [特征组](out/groups.json) · "
        "[配对明细](out/pairs.csv) · [独立复核](out/audit.json)" + "".join(extra_links),
    ])
    return "\n".join(lines) + "\n"


def main():
    manifest = json.loads((OUT / "manifest.json").read_bytes())
    stamp = json.loads((OUT / "audit.json").read_bytes())
    cs.check(stamp["status"] == "PASS" and stamp["manifest_hash"] == cs.sha(OUT / "manifest.json"),
             "评分需要通过独立复核的同一份月账")
    for path in (HERE / "PREREG.md", Path(cs.__file__).resolve()):
        cs.check(cs.sha(path) == manifest["sources"][path.relative_to(ROOT).as_posix()],
                 f"{path.name} 与复核版本不一致")
    for name in ("financial.json", "groups.json", "selection.json", "pairs.csv",
                 "summary.csv", "monthly.csv", "attribution.csv", "leave_year.csv"):
        cs.check(cs.sha(OUT / name) == manifest["outputs"][name], f"{name} 与清单不一致")
    extra_links = []
    for name, title in (("pre_summary.csv", "预热期单腿摘要"), ("grid.csv", "验证期各 K 结果"),
                        ("coverage.csv", "目标权重诊断"), ("coefficients.csv", "逐年系数"),
                        ("fits.csv", "风险模型收敛记录")):
        if name in manifest["outputs"]:
            cs.check(cs.sha(OUT / name) == manifest["outputs"][name], f"{name} 与清单不一致")
            extra_links.append(f" · [{title}](out/{name})")

    scope = json.loads((OUT / "financial.json").read_bytes())["scope"]
    winner = json.loads((OUT / "selection.json").read_bytes())["winner"]
    groups = json.loads((OUT / "groups.json").read_bytes())
    cases = designs(scope, winner, groups)
    edges = manifest["contrasts"]
    expected = {("four_iv" if new == "financial" else "financial", new) for new in cases}
    cs.check(isinstance(edges, list) and len(edges) == len(expected)
             and all(isinstance(e, list) and len(e) == 2 for e in edges)
             and set(map(tuple, edges)) == expected, "清单与预登记对照方向或数量不符")
    names = [name for _, new in edges for name in (new + ".json", new)] + ["SCORING.md"]
    for name in names:
        cs.check(not (HERE / name).exists(), f"已有 {name}，拒绝覆盖")

    pairs = checked_pairs(cs.audit.read(OUT / "pairs.csv"), edges)
    stats = cs.audit.read(OUT / "summary.csv").set_index(
        ["spec", "mode", "portfolio", "period"], verify_integrity=True)
    pre = None
    if "pre_summary.csv" in manifest["outputs"]:
        pre = cs.audit.read(OUT / "pre_summary.csv").set_index("spec", verify_integrity=True)
    configs = [configuration(old, new, cases, scope, pairs.xs((old, new), level=["ref", "spec"]),
                             stats, pre) for old, new in edges]

    # compare_strategy 按配置文件旁的 out 校验并生成整包。暂存全组，避免中途失败留下半套报告。
    with tempfile.TemporaryDirectory(dir=HERE) as folder:
        stage = Path(folder)
        (stage / "out").mkdir()
        for name in ("manifest.json", "audit.json", "monthly.csv", "summary.csv", "pairs.csv", "attribution.csv"):
            shutil.copyfile(OUT / name, stage / "out" / name)
        for cfg in configs:
            case = stage / (cfg["new"] + ".json")
            case.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            with redirect_stdout(StringIO()):
                cs.main(case)
        (stage / "SCORING.md").write_text(overview(configs, pairs, scope, extra_links), encoding="utf-8")
        for name in names:
            (stage / name).rename(HERE / name)
    print(HERE / "SCORING.md")


if __name__ == "__main__":
    main()
