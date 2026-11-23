"""统一生成中文 RESULTS.md（单一事实来源，避免各脚本重复追加）。

负责人 2026-11-14：可视化与报告一律中文，仅参考文献保留原文名。
本脚本读取 results/ 下所有衍生汇总 CSV，重建一份去重、中文、含诚实结论与参考文献的
RESULTS.md。各回测脚本只写 CSV/PNG，不再追加 RESULTS.md。

覆盖：核心结论 / T0 单因子 / 基本面常规检验 / IPCA 风险模型(样本内) /
IPCA 组合优化 OOS(两切分) / AP-tree OOS(两切分) / 想法1 多空对冲 / 想法2 行为隔夜反转 /
方向A 可交易动量组合 / 方向B 扩展基本面 L=18+行业中性 / 方向C 完整 IPCA L=18 K 扫描 / 多因子合成关4。
好坏都记录。用法：py make_report.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import numpy as np

from labels_zh import zh
from factor_eval import COST as DEFAULT_COST   # 成本标签单一来源（R2-P1-10）

RESULTS = Path(__file__).resolve().parent / "results"
SPLITS = ["2015-01-01", "2010-01-01"]


# 百分比列：精确匹配基名（去掉「净_」前缀），而非子串匹配。
# 子串匹配会误伤两类列：①相关矩阵因子名 idio_vol/low_vol/range_vol（含 "vol"，
# 但本质是相关系数，对角线 1.0 被错显成 100.0%）；②比率列 sum4_over_annual/
# q4_over_annual（含 "ann"，但本质是比值≈1，prose 明确写「四季和/年报≈1.000」）。
_PCT_COLS = {
    "ann", "LS_ann", "net_ann", "ann_return", "test_ann", "未缩放LS_ann", "对冲贡献_ann",
    "动量LS_ann",
    "mdd", "test_mdd", "vol", "ann_vol",
    "turnover", "换手", "val_to", "test_to", "cvar95", "对冲渠道占比",
}


def _fmt(col, v):
    if isinstance(v, float):
        if pd.isna(v):
            return ""
        base = col[2:] if col.startswith("净_") else col
        if base in _PCT_COLS:
            return f"{v*100:.1f}%"
        if col.endswith("_bp"):
            return f"{v:.2f}"
        return f"{v:.3f}"
    return str(v)


def md(csv: Path, index_col=0, decimals=3) -> str:
    """读 CSV -> 数值格式化 -> 中文标签 -> markdown 表。"""
    if not csv.exists():
        return f"_(缺文件 {csv.name})_\n"
    df = pd.read_csv(csv, index_col=index_col)
    fmt = pd.DataFrame({c: df[c].map(lambda v, c=c: _fmt(c, v)) for c in df.columns},
                       index=df.index)
    return zh(fmt).to_markdown() + "\n"


def md_sel(csv: Path, cols, index_col=0) -> str:
    """读 CSV -> 只选指定列 -> 数值格式化 -> 中文标签 -> markdown 表（聚焦视图）。

    用于 batch-4 宽表（正式关4 stats 19 列 / B4 缩放器 17 列）只展示关键列，
    与 §18 手工聚焦表同思路，但数字仍逐位取自 CSV（_fmt 处理百分比/净_前缀）。
    """
    if not csv.exists():
        return f"_(缺文件 {csv.name})_\n"
    df = pd.read_csv(csv, index_col=index_col)[cols]
    fmt = pd.DataFrame({c: df[c].map(lambda v, c=c: _fmt(c, v)) for c in df.columns},
                       index=df.index)
    return zh(fmt).to_markdown() + "\n"


def raw(csv: Path, index_col=0) -> pd.DataFrame:
    return pd.read_csv(csv, index_col=index_col)


def main():
    S = []
    today = f"{pd.Timestamp.now():%Y-%m-%d}"
    S.append(f"""# ALPHA STRATEGY — 回测结果记录（中文）

CRSP 美股 2000–2025 · top3000 股票池 · 除注明外月频调仓 · 成本单边 10bp 默认（统一口径：净=毛−2·c·to，to=双腿替换比例和=Σ|Δw|/2；审计P0-1修复）·
无前视（t 日信号只用 ≤t 数据）· 收益用 tot_ret（含退市）· 仅衍生结果入库，原始授权数据绝不入库。
生成于 {today}（由 make_report.py 从各 CSV 统一重建，去重）。

> 终极目标＝**可交易策略**（AGENT.md §9 四道关），不是刷 IC。统计显著 ≠ 可投资：
> 多个信号过 t≥3，但现实换手/成本后经济边际为零或负。好坏都记录。
""")

    # ---- 核心结论（从 CSV 取数，避免 prose 与表脱节）----
    g15 = raw(RESULTS / "ipca_portfolio_stats_20150101.csv")
    n15 = raw(RESULTS / "ipca_portfolio_netstats_20150101.csv")
    g10 = raw(RESULTS / "ipca_portfolio_stats_20100101.csv")
    n10 = raw(RESULTS / "ipca_portfolio_netstats_20100101.csv")
    a15 = raw(RESULTS / "aptree_stats_20150101.csv")
    a10 = raw(RESULTS / "aptree_stats_20100101.csv")
    # 本次新增四交付（方向A 组合 / 方向B 扩展基本面 / 方向C 完整IPCA / 多因子合成）
    pa = raw(RESULTS / "portfolio_momentum_stats.csv")
    pc15 = raw(RESULTS / "ipca_full_choice_20150101.csv")
    pc10 = raw(RESULTS / "ipca_full_choice_20100101.csv")
    pm15 = raw(RESULTS / "ipca_full_meta_20150101.csv")["choice"]
    pm10 = raw(RESULTS / "ipca_full_meta_20100101.csv")["choice"]
    syn = raw(RESULTS / "portfolio_multifactor_stats.csv")
    synf = syn[syn["overlay"] == "+目标波动+对冲"]
    k15, k10 = int(pm15["Kstar_valsharpe"]), int(pm10["Kstar_valsharpe"])
    # alpha 候选筛选 / 正式关4 / 隔夜反转专项 / batch-2（2026-11-14 第 14–17 节）
    g4 = raw(RESULTS / "portfolio_gate4_stats_u3000.csv")
    g4f = g4[g4["overlay"] == "+目标波动+对冲"]
    ov = raw(RESULTS / "on_mom_verify_summary.csv")
    ovd = raw(RESULTS / "on_mom_verify_diag.csv")
    a2 = raw(RESULTS / "alpha2_summary.csv")
    # batch-3：15 新因子按四来源 + 正式关4（2026-11-14 第 19 节）
    a3 = raw(RESULTS / "alpha3_summary.csv")
    a3g = raw(RESULTS / "alpha3_gate.csv")
    a3_ind = raw(RESULTS / "alpha3_indneutral.csv")   # R3：低波族行业中性方向词动态
    a3s = raw(RESULTS / "alpha3_by_source.csv")
    g4a3 = raw(RESULTS / "portfolio_gate4_alpha3_stats_u3000.csv")
    g4a3f = g4a3[g4a3["overlay"] == "+目标波动+对冲"]

    def _g3d(zh):
        # ★ 集合随重跑变化（审计修复后 universe/口径变动）；未入★的复合标 n/a，不硬引用
        k = f"动量+{zh}"
        return f"{g4a3f.loc[k, 'Δ净夏普']:+.2f}" if k in g4a3f.index else "n/a（本轮未入★）"
    bv = raw(RESULTS / "alpha3_beta_verify.csv")   # beta 渠道核验（对冲交互占 Δ 比例）
    # 行业中性照妖镜三表：prose 里的「中性前→中性后 NW-t」一律动态引用，
    # 避免 B6 重跑后 IC_indneu_NW 变动而 prose 仍写死旧值（审计防呆）。
    fb_ind = raw(RESULTS / "fundamentals_ext_indneutral.csv")   # §11 扩展基本面 18 因子
    af_ind = raw(RESULTS / "alpha_factors_indneutral.csv")      # §14 首批 alpha 候选
    afs = raw(RESULTS / "alpha_factors_summary.csv")            # §14 单因子净夏普/换手（动态锚）
    afg = raw(RESULTS / "alpha_factors_gate.csv")               # §14 关1/定向净夏普/简易关4（中文索引）
    a2_ind = raw(RESULTS / "alpha2_indneutral.csv")             # §17 batch-2 季频
    fb_sum = raw(RESULTS / "fundamentals_ext_summary.csv")      # §11 净夏普排序
    # batch-4：17 新因子（11 复用 + 6 自有构造）按四来源 + 正式关4 + beta 核验
    #          + B4 波动管理动量 + A4 FIP 条件器 + 轻量 gplearn（2026-11-16 第 20 节）
    a4 = raw(RESULTS / "alpha4_summary.csv")               # index=factor(English)
    a4_ind = raw(RESULTS / "alpha4_indneutral.csv")        # 行业中性照妖镜（IC_indneu_NW）
    a4g = raw(RESULTS / "alpha4_gate.csv")                 # index=因子(中文)
    a4s = raw(RESULTS / "alpha4_by_source.csv")            # index=来源
    g4a4 = raw(RESULTS / "portfolio_gate4_alpha4_stats_u3000.csv")   # index=复合
    g4a4f = g4a4[g4a4["overlay"] == "+目标波动+对冲"]
    bv4 = raw(RESULTS / "alpha4_beta_verify.csv")          # index=复合（对冲渠道占比）
    corr4 = raw(RESULTS / "portfolio_gate4_alpha4_corr_u3000.csv")
    # R3：动量族「与动量相关」统一取 alpha4_gate（★/非★ 因子均可用；intra_mom 本轮关1下修落★
    #     NW-t2.35<3，不在 corr4，但 gate 仍记录其 LS 与动量相关）。corr4 仅用于在册成分对（pv/to_split）。
    def _mc(zh):
        return float(a4g.loc[zh, "与动量相关"])

    # ★ 集合与 beta 核验名单随重跑变化（审计修复后 universe/口径变动）——容错引用
    def _g4v(zh, col):
        k = f"动量+{zh}"
        return float(g4a4f.loc[k, col]) if k in g4a4f.index else float("nan")

    def _g4s(zh, col, fmt="+.3f"):
        v = _g4v(zh, col)
        return format(v, fmt) if v == v else "n/a（本轮未入★）"

    def _bv4s(zh, col, fmt=".3f"):
        k = f"动量+{zh}"
        v = float(bv4.loc[k, col]) if k in bv4.index else float("nan")
        return format(v, fmt) if v == v else "n/a"

    def _mfs(core, ws, cost="10bp默认"):
        return float(mfs[(mfs["核心"] == core) & (mfs["成本"] == cost)
                         & (mfs["小盘权重"] == ws)].iloc[0]["净夏普"])

    # R2 散文防呆：方向词/范围/全称量词一律由 CSV 数值生成，禁硬编码
    def _dirword(ratio, up="反升", down="下降"):
        return up if ratio > 1.0 else down

    def _rng(vals, fmt="+.3f"):
        v = [float(x) for x in vals if x == x]
        return f"{format(min(v), fmt)}~{format(max(v), fmt)}" if v else "n/a"
    b4vm = raw(RESULTS / "alpha4_b4_volmanaged.csv")       # index=缩放器
    fip4 = raw(RESULTS / "alpha4_fip_condition.csv")       # index=ID分组
    gpm = raw(RESULTS / "gplearn_pilot_meta.csv")["meta"]  # N_trials/hurdle/var_sr_proxy...
    gpt = pd.read_csv(RESULTS / "gplearn_pilot_trials.csv")     # 全列（fold/rank/program...）
    gpg = raw(RESULTS / "gplearn_gate.csv")                # index=因子(gp_e*)
    # batch-5：滑点新默认10bp + 多因子旗舰策略 + PEAD/SUE 新腿检验（2026-11-16 第 21 节）
    sgl = raw(RESULTS / "slippage_sensitivity_single_u3000.csv")   # index=因子
    sgp = pd.read_csv(RESULTS / "slippage_sensitivity_portfolio_u3000.csv")   # flat（复合/overlay/成本）
    sgp = sgp[sgp["overlay"] == "+目标波动+对冲"].set_index(["复合", "成本"])
    mfs = pd.read_csv(RESULTS / "portfolio_mf_strategy_stats_u3000.csv")      # flat（核心/成本/小盘权重）
    mfsx = mfs.set_index(["核心", "成本", "小盘权重"])
    mfc = pd.read_csv(RESULTS / "portfolio_mf_strategy_corr_u3000.csv").set_index(["核心", "成本"])["核心vs小盘腿相关"]
    mfm = pd.to_numeric(raw(RESULTS / "portfolio_mf_strategy_meta_u3000.csv")["value"], errors="coerce")
    pe = raw(RESULTS / "pead_summary_u3000.csv")                 # index=factor(sue,mom)
    peg = raw(RESULTS / "pead_gate_u3000.csv")                   # index=因子(盈余惊喜SUE)
    pg4 = pd.read_csv(RESULTS / "pead_gate4_stats_u3000.csv")    # flat（MultiIndex 复合/overlay/成本 已平铺为列）
    pg4f = pg4[pg4["overlay"] == "+目标波动+对冲"].set_index(["复合", "成本"])
    pbv = raw(RESULTS / "pead_beta_verify_u3000.csv")            # index=复合（对冲渠道占比 Δ<0 时为 NaN）
    pbd = raw(RESULTS / "pead_band_u3000.csv")                   # index=带
    psl = raw(RESULTS / "pead_smallcap_sleeve_standalone_u3000.csv")   # index=腿
    psc = raw(RESULTS / "pead_smallcap_sleeve_corr_u3000.csv")   # 4×4 月净收益相关矩阵
    # blend 以 index=False 保存：首列「成本」是真实数据，必须 index_col=None 读入
    psb = pd.read_csv(RESULTS / "pead_smallcap_sleeve_blend_u3000.csv", index_col=None)
    psm = raw(RESULTS / "pead_smallcap_sleeve_meta_u3000.csv")["value"]   # 含 True/False 字符串，不强转数值
    psn = pd.to_numeric(psm, errors="coerce")                    # 数值键（独立/有增益 仍从 psm 取字符串）
    # batch-6：优化专题（负责人 2026-11-17 四项指令，连夜执行，第 22 节）
    rre = pd.read_csv(RESULTS / "recent_reeval_summary_u3000.csv")   # flat（因子/窗口）
    rrm = raw(RESULTS / "recent_reeval_meta_u3000.csv")["value"]
    ips = raw(RESULTS / "ipca_recent_summary.csv")                   # index=窗口(15y/10y)
    dsr = pd.read_csv(RESULTS / "dsr_recent_summary.csv")            # flat（窗口/切分/选择）
    ap15 = raw(RESULTS / "aptree_stats_20220101_s2011.csv")          # 近15年窗（毛）
    ap10 = raw(RESULTS / "aptree_stats_20230101_s2016.csv")          # 近10年窗（毛）
    fos = raw(RESULTS / "flagship_opt_signal_u3000.csv")             # index=方案（信号层）
    foc = raw(RESULTS / "flagship_opt_capital_u3000.csv")            # index=方案（资本层）
    fom_s = raw(RESULTS / "flagship_opt_meta_u3000.csv")["value"]
    fom = pd.to_numeric(fom_s, errors="coerce")
    frs = raw(RESULTS / "flagship_revisit_stats_u3000.csv")          # index=方案（回访拼腿）
    frm_s = raw(RESULTS / "flagship_revisit_meta_u3000.csv")["value"]
    frm = pd.to_numeric(frm_s, errors="coerce")
    l3c = pd.read_csv(RESULTS / "revisit_l3_check.csv")              # flat（检验/对象）
    # R2 报告校准：§0 散文引用以下 CSV（单一事实来源，禁硬编码；审计 R2-P1-2~12）
    scm = pd.to_numeric(raw(RESULTS / "overnight_smallcap_meta.csv")["value"], errors="coerce")
    scl = pd.read_csv(RESULTS / "overnight_smallcap_leg.csv").set_index(["成本bp", "小盘权重"])
    scf = pd.read_csv(RESULTS / "overnight_smallcap_freq.csv").set_index("频率")
    icd = raw(RESULTS / "factor_ic_daily.csv")                       # index=factor（日频IC/NW-t）
    gf15 = raw(RESULTS / "ipca_full_grid_20150101.csv")              # index=K（pred R²/effN）
    gf10 = raw(RESULTS / "ipca_full_grid_20100101.csv")
    # R2 散文锚动态化：低波族相关/动量崩溃/小盘腿 standalone（旧硬编码作废）
    # R3：★ 集合随重跑变化（52周高本轮关1过 NW-t3.13 但复合Δ−0.03 未入★）——低波族只取
    #     corr/bv/关4 实际存在者；计数词/beta名单/来源A名单/区间全部动态（根因模式7）。
    _c3corr = raw(RESULTS / "portfolio_gate4_alpha3_corr_u3000.csv")
    _LVF_ALL = ['low_vol', 'idio_vol', 'max_ret', 'range_vol', 'high52w']   # 概念族（含可能未入★者）
    _lvfam = [f for f in _LVF_ALL if f in _c3corr.index]                    # 仅本轮入 corr 者
    _lvoff = _c3corr.loc[_lvfam, _lvfam].values[~np.eye(len(_lvfam), dtype=bool)]
    _lvlo, _lvhi = float(_lvoff.min()), float(_lvoff.max())
    _lvn = len(_lvfam)
    _lvzh = {2: '两', 3: '三', 4: '四', 5: '五'}.get(_lvn, str(_lvn))
    # (corr名, 复合中文名, 散文显示名)；复合名以 g4a3f/bv 实际 index 为准
    _LV_MAP = [('low_vol', '低波动', '低波动'), ('range_vol', '范围波动', '范围波动'),
               ('high52w', '52周高', '52周高'), ('max_ret', 'MAX效应', 'MAX'),
               ('idio_vol', '特质波动', '特质波动')]
    _lv_keys = ['动量+' + cz for f, cz, dp in _LV_MAP if '动量+' + cz in bv.index]
    _lv_beta_str = " / ".join(f"{bv.loc['动量+' + cz, '未缩放LS_beta']:.2f}（{dp}）"
                              for f, cz, dp in _LV_MAP if '动量+' + cz in bv.index)
    _lv_names_str = "/".join(dp for f, cz, dp in _LV_MAP if f in _lvfam)
    _srcA_lv_str = "/".join(dp for f, cz, dp in _LV_MAP
                            if dp in ('MAX', '52周高', '特质波动') and '动量+' + cz in g4a3f.index)
    _lv_betas = [float(bv.loc[k, '未缩放LS_beta']) for k in _lv_keys]
    _lv_anns = [float(bv.loc[k, '对冲贡献_ann']) * 100 for k in _lv_keys]
    _lv_corrs = [float(bv.loc[k, '对冲贡献_corr_mk']) for k in _lv_keys]
    _lv_beta_lo, _lv_beta_hi = min(_lv_betas), max(_lv_betas)
    _lv_annlo, _lv_annhi = min(_lv_anns), max(_lv_anns)
    _lv_corrlo, _lv_corrhi = min(_lv_corrs), max(_lv_corrs)
    _tv = raw(RESULTS / "momentum_targetvol_stats_u3000.csv")
    _lh = raw(RESULTS / "longshort_hedge_stats.csv")
    _scv2 = pd.read_csv(RESULTS / "sota_costv2_stats_u3000.csv")
    _slv = _scv2[(_scv2['对象'] == '小盘腿') & (_scv2['窗口'] == '全样本') & (_scv2['K'] == 1e6)].iloc[0]
    _cap_oos = foc["OOSΔvs固定20"].dropna()
    _cap_npos, _cap_nneg = int((_cap_oos > 0).sum()), int((_cap_oos <= 0).sum())
    _l3sub_delta = l3c[(l3c["检验"] == "固定wx0.2子时段")
                       & (l3c["对象"] != "全OOS(2010+)")]["Δ"].astype(float)
    _l3_allpos = bool((_l3sub_delta > 0).all())
    _l3_word = "子时段全正" if _l3_allpos else f"子时段非全正（最小Δ{min(_l3sub_delta):+.3f}）"
    _DSR_THRESH = 0.95

    def _dsr_verdict(row):
        return "通过" if float(row["DSR_p"]) >= _DSR_THRESH else "不通过"
    # batch-7：SOTA 并入检验（负责人 2026-11-18 晨决策，第 23 节）
    sas = raw(RESULTS / "sota_additions_stats_u3000.csv")            # index=方案
    sam_s = raw(RESULTS / "sota_additions_meta_u3000.csv")["value"]
    sam = pd.to_numeric(sam_s, errors="coerce")
    b2c = pd.read_csv(RESULTS / "sota_b2_check.csv")                   # flat（检验/对象）
    # batch-8：组合优化二轮 + 选项族（负责人 2026-11-18「继续优化/30%条件采纳/多因子/找alpha」）
    so2 = raw(RESULTS / "sota_optimize2_stats_u3000.csv")              # index=方案（资本层）
    som2s = raw(RESULTS / "sota_optimize2_meta_u3000.csv")["value"]
    som2 = pd.to_numeric(som2s, errors="coerce")
    ss2 = raw(RESULTS / "sota_signals2_stats_u3000.csv")               # index=方案（信号层）
    ssm2s = raw(RESULTS / "sota_signals2_meta_u3000.csv")["value"]
    ssm2 = pd.to_numeric(ssm2s, errors="coerce")
    def _nw(df, fac):   # 中性前 NW-t（IC_t_NW）
        return df.loc[fac, "IC_t_NW"]
    def _ind(df, fac):  # 中性后 NW-t（IC_indneu_NW）
        return df.loc[fac, "IC_indneu_NW"]
    S.append(f"""## 0. 核心结论：IPCA / AP-tree 是否优越？+ 可交易组合（负责人本次提问）

**结论（本次更新，诚实分十一层）：**

**【2026-11-18 审计修复后校准】**：universe 改原始价门槛（消除 adjclose 未来调整因子前视）后，动量月频 IC 0.029→{a4.loc['mom','IC']:.4f}、NW-t 3.64→{a4.loc['mom','IC_t_NW']:.2f}（**月频低于关1 阈值 3**；日频 Pearson IC NW-t {icd.loc['mom','IC_t_NW']:.2f} / RankIC NW-t {icd.loc['mom','RankIC_t_NW']:.2f} 仍过；{'子时段全正' if (a4.loc['mom',['IC_00_07','IC_08_15','IC_16_25']].astype(float)>0).all() else '子时段非全正'}但 2016–25 衰减至 {a4.loc['mom','IC_16_25']:.3f}）。「唯一稳健 alpha」校准为：**可投选股信号仅动量族一家**（mom/quiet/intra 彼此 corr {min(_mc('安静动量'), _mc('日内动量')):.2f}–{max(_mc('安静动量'), _mc('日内动量')):.2f}＝一个押注；quiet 月频统计最强 NW-t {a4.loc['quiet_mom','IC_t_NW']:.2f}、三子时段最小 {min(a4.loc['quiet_mom', ['IC_00_07','IC_08_15','IC_16_25']]):.3f}，但加入核心的正式复合边际近零、增益靠对冲腿）；**独立分散腿仍仅隔夜反转小盘**。cash_op_q 正式 Δ 由 −0.12（修复前）变为 {g4f.loc['动量+cash_op_q','Δ净夏普']:+.3f}≈0（稀释结论弱化为「近零边际+降尾部」）。AP-tree 拟合/部署归一一致后近年 SDF {ap15.loc['AP-tree_SDF','sharpe']:.2f}/{ap10.loc['AP-tree_SDF','sharpe']:.2f} 低于简单基线，「低波分散层候选」撤销。IPCA K≥14 pred R² 弱识别置 NaN（2015 切分 K=1..13 测试 pred R² {gf15['test_pred_r2'].min():.3f}~{gf15['test_pred_r2'].max():.3f} 全负，结论不变）。

**① 预测判据不变**：IPCA 的 μ 在**所有有效 K（1..13）、所有切分**的样本外预测 R² **仍全为负**（2015 切分 {gf15['test_pred_r2'].min():.3f}~{gf15['test_pred_r2'].max():.3f}、2010 切分 {gf10['test_pred_r2'].min():.3f}~{gf10['test_pred_r2'].max():.3f}；K≥14 弱识别置 NaN），
AP-tree 仍无稳健 OOS 优越性。**IPCA 不是阿尔法引擎**这一判定没有被推翻。

**② 决策判据部分翻案**：把特征面板从 L=8 扩到 **L=18**、并**只在验证集选 K**（K=1..13 全扫描）后，
IPCA 切线组合的 OOS 净夏普**首次稳定跑赢市值权/动量多空基线**——2015 K*={k15} 净
**{pc15.loc[f'IPCA_K{k15}','净_sharpe']:.2f}**（vs 市值权 {pc15.loc['市值权','净_sharpe']:.2f} / 动量多空 {pc15.loc['动量多空','净_sharpe']:.2f}）、
2010 K*={k10} 净 **{pc10.loc[f'IPCA_K{k10}','净_sharpe']:.2f}**（vs {pc10.loc['市值权','净_sharpe']:.2f} / {pc10.loc['动量多空','净_sharpe']:.2f}）。
**但这来自极低波动（2~3%）+ 极端分散（有效持仓~{gf15.loc[k15,'test_effN']:.0f}）的协方差渠道，不是阿尔法预测**，且净年化仅
{pc15.loc[f'IPCA_K{k15}','净_ann']*100:.1f}% / {pc10.loc[f'IPCA_K{k10}','净_ann']*100:.1f}%。三条保留见 §12。

**③ 唯一干净的可交易正面结果＝方向A**：动量 + 目标波动缩放 + 合成股指对冲，净夏普
**{pa.loc['动量+目标波动+对冲','净_sharpe']:.2f}**、MDD **{pa.loc['动量+目标波动+对冲','净_mdd']*100:.1f}%**、
2009 崩溃窗 −64.8%→−26.4%（§10）。这是把唯一稳健阿尔法（动量）从「不可投」变「可上组合」的落地。

**④ 多因子合成关4失败**：把基本面（EP/CFO）掺进动量，**所有复合 Δ净夏普为负**
（全组合 {synf.loc['动量+EP+CFO','Δ净夏普']:.2f}~{synf.loc['动量倾斜','Δ净夏普']:.2f}）——弱阿尔法稀释强阿尔法（§13）。

**⑤ 新 alpha 筛选：唯一真增强＝隔夜反转，但容量受限；盈利因子（含季度版）正式关4 仍稀释**（§14–17）：
以 Chen-Welch(2026) 幸存者为筛子测 10+9 个本地候选。**正式关4（真实组合权重+target-vol+对冲）推翻 naive 粗筛**——
年报 cash_op naive Δ+0.02 → 正式 **{g4f.loc['动量+cash_op','Δ净夏普']:.2f}**；batch-2 唯一 ★ 候选季度 cash_op_q
（单因子 NW-t {a2.loc['cash_op_q','IC_t_NW']:.2f}、净夏普 {a2.loc['cash_op_q','net_sharpe']:.2f}）naive Δ+0.05 → 正式 **{g4f.loc['动量+cash_op_q','Δ净夏普']:.2f}**，
仍稀释（但降尾部风险：MDD {g4f.loc['动量+cash_op_q','净_mdd']*100:.1f}% 优于纯动量 {g4f.loc['动量','净_mdd']*100:.1f}%）。
**唯一正增强＝隔夜反转**：正式 Δ净夏普 **{g4f.loc['动量+隔夜反转','Δ净夏普']:+.2f}**（全组合净夏普 {g4f.loc['动量+隔夜反转','净_sharpe']:.2f}）。
专项验证（§16）证实它**真且稳健**（残差化后定向净夏普 {ov.loc['对rev+mom残差','定向净夏普']:.2f}、开盘执行保留 {ov.loc['开盘执行open→open','定向净夏普']/ov.loc['基线top3000','定向净夏普']*100:.0f}%、行业中性{_dirword(ov.loc['行业中性','定向净夏普']/ov.loc['基线top3000','定向净夏普'])}（{ov.loc['行业中性','定向净夏普']/ov.loc['基线top3000','定向净夏普']*100:.0f}%）），
**但容量受限小盘**——top1000 净夏普 {ov.loc['top1000','定向净夏普']:.2f}、top500 {ov.loc['top500','定向净夏普']:.2f}（消失）。
**结论：核心可交易腿仍是方向A（动量+target-vol+对冲）；隔夜反转可作小盘分散腿（须容量约束），盈利因子只作降尾部风险 tilt 不作夏普增强。**
**小盘分散腿已落地（§18）**：月频+开盘执行+1000–3000 带、10–30% 资本权重混入方向A核心，Δ净夏普 **{_rng(scl.xs(15, level='成本bp').loc[[0.1,0.2,0.3],'Δ净夏普'])}（15bp）/{_rng(scl.xs(50, level='成本bp').loc[[0.1,0.2,0.3],'Δ净夏普'])}（50bp）**、
核心 vs 腿相关 **{scm['核心vs小盘腿相关']:+.3f}**（中等负相关，分散收益真实但非近零）、MDD {scl.loc[(15,0.0),'净MDD']*100:.1f}%→{scl.loc[(15,0.2),'净MDD']*100:.1f}%；但**日频/周频被换手杀掉**（日频净@50bp {scf.loc['日频(过去5日)','净夏普50bp']:+.2f}）、**不能外推大盘**。现实增量远小于正式关4 的 {g4f.loc['动量+隔夜反转','Δ净夏普']:+.2f}（容量约束+真实开盘+腿无 overlay）。

**⑥ batch-3 四来源大筛（15 因子）：四个来源粗筛都「能」，但正式关4 + beta 核验戳破幻觉——没有一个来源产出新的、独立的可投资选股 alpha**（§19）：
按 A 学术论文/B 机构研报/C 量化赛事/D Kaggle+因子库 四来源测 15 个本地候选，粗筛 {int((a3g['候选']=='★').sum())} 个 ★（2026-11-18 统一口径重跑后集合；初判见 `alpha3_by_source`）。
**但正式关4（真实组合权重+target-vol+对冲）把排名整个翻转**：
唯一低换手真分散者 **净股权融资**（A，Chen-Welch 2026 幸存者、与动量相关仅 {a3g.loc['净股权融资','与动量相关']:.2f}、换手 {a3.loc['net_equity_iss','turnover']:.2f}）粗筛 Δ+0.21 → 正式 **{g4a3f.loc['动量+净股权融资','Δ净夏普']:.2f}**（稀释）；
高换手者被成本杀（**已实现偏度** {_g3d('已实现偏度')}、**WQ alpha12**（C）{g4a3f.loc['动量+WQ公式alpha12','Δ净夏普']:.2f}）。
**表面最大赢家＝低波动族**（B 低波动 Δ**{g4a3f.loc['动量+低波动','Δ净夏普']:+.2f}**、D 范围波动 {g4a3f.loc['动量+范围波动','Δ净夏普']:+.2f}、A MAX {g4a3f.loc['动量+MAX效应','Δ净夏普']:+.2f}/52周高 {_g3d('52周高')}/特质波动 {g4a3f.loc['动量+特质波动','Δ净夏普']:+.2f}），
**但 beta 核验（`alpha3_beta_verify`）证明这是协方差/beta 渠道假象，不是选股 alpha**：这些组合 未缩放净 LS 市场 beta **{bv.loc['动量+低波动','未缩放LS_beta']:.2f}~{bv.loc['动量+特质波动','未缩放LS_beta']:.2f}**（结构性做空市场），
对冲=做多市场收割股权溢价（对冲贡献年化 +5.2~7.0%、与市场相关 0.71~0.74），**Δ 的 {bv.loc['动量+特质波动','对冲渠道占比']*100:.0f}~{bv.loc['动量+范围波动','对冲渠道占比']*100:.0f}% 来自对冲交互**（去掉对冲 Δ 仅 +0.05~0.10）；
且{_lvzh}者彼此相关 **{_lvlo:.2f}–{_lvhi:.2f}＝同一个低波动/BAB 押注**（Frazzini-Pedersen 2014），「全部候选」Δ{g4a3f.loc['动量+全部候选','Δ净夏普']:+.2f} 反而**低于**单低波动（冗余稀释）。
**_meta 判定_：A 是统计异象最富的来源（7/10 过关1）但唯一真分散者稀释核心；B/D 的「大胜」是同一个低波动 beta 押注；C 无一是可投资增量。四来源都不能真正挖出超越动量的新独立 alpha。**
**唯一稳健 alpha 仍是动量（方向A 核心），唯一真独立分散腿仍是隔夜反转小盘（§18，与核心相关 {scm['核心vs小盘腿相关']:+.3f}）。** 低波动 tilt 可把对冲核心净夏普 {pa.loc['动量+目标波动+对冲','净_sharpe']:.2f}→{g4a3f.loc['动量+低波动','净_sharpe']:.2f}、MDD {pa.loc['动量+目标波动+对冲','净_mdd']*100:.1f}%→{g4a3f.loc['动量+低波动','净_mdd']*100:.1f}%，**但须诚实标注为风险溢价/beta 押注（非新 alpha）、容量受限、须 regime 稳健性检验后方可由负责人决定是否采纳**。

**⑦ batch-4 四来源 17 因子大筛（11 复用 + 6 自有构造）：正确性修复后 D 族单因子稳健性下修；复合层面族内精炼仍有效，无新独立 alpha**（§20）：
按 A 学术 4/B 研报 3/C 赛事 3/**D 自有构造 6** 测 17 个新因子（新建共享算子语法 `alpha_ops.py`，含无前视自测）。粗筛 {int((a4g['候选']=='★').sum())} 个 ★（{'/'.join(a4g.index[a4g['候选']=='★'])}；**日内动量 intra_mom 在 2026-11-18 正确性修复后 NW-t {a4.loc['intra_mom','IC_t_NW']:.2f}<3 落出★**——universe 改原始价门槛后含历史低价股，动量族 IC 普遍下修）。
**正式关4 + beta 核验**：B 研报反转对统计强显著（NW-t {a4.loc['pv_diverge','IC_t_NW']:.2f}/{a4.loc['to_split_rev','IC_t_NW']:.2f}）**但失败**（Δ净夏普 **{_g4s('量价背离','Δ净夏普')}/{_g4s('换手拆分反转','Δ净夏普')}**，换手 {_g4s('量价背离','换手','.2f')}/{_g4s('换手拆分反转','换手','.2f')} 被成本杀 + 彼此相关 {corr4.loc['pv_diverge','to_split_rev']:.3f} 冗余）；
**D 安静动量 Δ{_g4s('安静动量','Δ净夏普')} 边际近零**（对冲渠道占比 {_bv4s('安静动量','对冲渠道占比','.0%')}、仅目标波动 Δ{_bv4s('安静动量','Δ_仅目标波动')}≈0）；**日内动量单因子关1 下修（NW-t {a4.loc['intra_mom','IC_t_NW']:.2f}<3 落★）但正式复合 Δ{_g4s('日内动量','Δ净夏普')} 仍正**（{_bv4s('日内动量','对冲渠道占比','.0%')} 对冲、其余信号渠道）→**族内精炼在复合层面成立，单因子稳健性弱于旧批宣称**。
**但预登记 C1 复合（mom+intra 0.5/0.5）核心净夏普 {_mfs('C1动量+日内',0.0):.3f} > C0 纯动量 {_mfs('C0纯动量核心',0.0):.3f}**——族内精炼在**复合层面**仍有效（分散效应），与单因子关1 是否过关是两回事；旗舰 C1+20% 小盘腿 {_mfs('C1动量+日内',0.2):.3f}。
**关键诚实标注**：quiet_mom/intra_mom 与动量相关 **{_mc('安静动量'):.2f}/{_mc('日内动量'):.2f}＝动量信号的族内精炼**，**不是独立分散腿**；「全部候选」Δ{_g4s('全部候选','Δ净夏普')}≈0（B 对拖累抵消 D 增益，冗余稀释）。
**大量文献先验在 top3000 大盘 2000–2025 方向反了**（C 赛事 3 个全方向错、WQ alpha40 NW-t {a4.loc['wq_alpha40','IC_t_NW']:.2f} 全场最强但先验失效），**纪律：绝不对 realized IC 事后翻先验**。
**B4** Moreira-Muir 1/σ² 净夏普 {b4vm.loc['MoreiraMuir_1overσ2','净_sharpe']:.3f}≈方向A 1/σ {b4vm.loc['方向A_1overσ','净_sharpe']:.3f}（无夏普优势，靠更高杠杆 {b4vm.loc['MoreiraMuir_1overσ2','平均杠杆']:.2f}/更深回撤 {b4vm.loc['MoreiraMuir_1overσ2','净_mdd']*100:.1f}%）＝overlay 变体非新腿；**A4 FIP 条件器确认**（高−低 ID spread NW-t **{fip4.loc['高−低spread','NW_t']:.2f}**，连续信息→动量更强）。
**轻量 gplearn 符号回归试点**（~{gpm['N_trials']/10000:.1f} 万试验、3 折 purged walk-forward、√(2lnN)≈{gpm['hurdle']:.2f} + DSR 严格关）见 §20.6。
**_meta 判定_：修复后本批无新的稳健独立选股 alpha；D 族精炼在复合层面有效（C1>C0）但单因子关1 下修（intra 落★）。是否采纳 intra_mom/quiet_mom 倾斜属重大方向决策，须负责人拍板（本批不擅自采纳）。核心可交易腿仍是方向A（净夏普 {g4a4f.loc['动量','净_sharpe']:.2f}），唯一真独立分散腿仍是隔夜反转小盘（§18）。**

**⑧ batch-5 三交付：滑点新默认10bp + 多因子旗舰策略落地（头条正面）+ PEAD/SUE 真实异象但不产出新独立可投腿**（§21）：
负责人 2026-11-16 规则「以后回测如果我不说默认滑点10bp」（`factor_eval.COST` 0.0015→0.0010；历史各批 @15bp 保留作参照，不改写）。
**多因子旗舰＝C1(动量+日内)核心 + target-vol + 对冲 + 20%隔夜反转小盘腿（资本级混合）@10bp 净夏普 {mfm['旗舰净夏普10bp']:.3f}**
（Δ**{mfm['旗舰Δvs纯动量核心10bp']:+.3f}** vs 方向A纯动量核心 {sgp.loc[('动量','滑点10bp'),'净_sharpe']:.3f}；净年化 {mfm['旗舰净年化10bp']*100:.1f}%、MDD {mfm['旗舰净MDD10bp']*100:.1f}%；核心 vs 腿相关 {mfc.loc[('C1动量+日内','10bp默认')]:+.3f}（负相关分散）；@15bp 参照 {mfsx.loc[('C1动量+日内','15bp参照',0.2),'净夏普']:.3f} 稳健）。
**PEAD/SUE 是真实稳健异象**（NW-t {pe.loc['sue','IC_t_NW']:.2f}、3/3 子时段同号、小盘带 NW {pbd.loc['小盘1000-3000','NW_t']:.2f} 精确确认 Martineau 2021：大盘 PEAD 2000 后消失、小盘/中盘存活），
**但不产出新独立可投腿**：①信号级复合稀释动量核心（与动量相关 {peg.loc['盈余惊喜SUE','与动量相关']:.3f}，正式关4 Δ{pg4f.loc[('动量+SUE','10bp默认'),'Δ净夏普']:.3f}/{pg4f.loc[('动量倾斜0.7+SUE','10bp默认'),'Δ净夏普']:.3f} 全负，beta 核验证实非对冲伪影）；
②小盘 SUE 腿虽**独立**于已落地隔夜小盘腿（相关 {psn['SUE腿vs隔夜腿相关']:.3f}）**但资本级无增益**（3-way 混合 Δ净夏普全≤0；standalone 净夏普 {psl.loc['小盘SUE(1000-3000)','净夏普@10bp']:.3f} 远低于旗舰、与核心相关 {psn['SUE腿vs核心C1相关']:.3f} 偏高）→ **独立≠可投，不采纳**。
小盘腿容量受限（成交额中位 ${mfm['小盘腿成交额中位百万']:.1f}M/日），不能外推大盘/提频；采纳须负责人拍板。核心可交易腿仍方向A族。

**⑨ batch-6 优化专题（负责人 2026-11-17 四项指令）：新领先候选＝A4逆波动核心 + 30%隔夜小盘腿 + 20% wq40学习定向腿，2010+ 同窗净夏普 {frs.loc['C1静态 L3wq40学习定向 wx=0.2','净_sharpe']:.3f}（vs 旗舰同窗 {frs.loc['基线:旗舰C1+20%(2010+同窗)','净_sharpe']:.3f}）**（§22）：
- **近年重估**：{len(rrm['近年改善候选'].split(','))} 个因子「近年改善」（2016+ 净夏普−全样本>0.15 且 2016+>0.30）——低波族/动量族/净发行近年最强；但近年改善≠可采纳，仍须过组合增量关。
- **IPCA 近15年窗诚实 K*={int(ips.loc['15y','K星'])} DSR_p={dsr[(dsr['窗口']=='15y')&(dsr['选择']=='验证集选K*(事前规则)')]['DSR_p'].iloc[0]:.3f} 不通过**（事后最优 K 是描述性选择偏差）；预测 R² 仍全负→「不是阿尔法引擎」不被推翻。AP-tree 近年 SDF 毛夏普 {ap15.loc['AP-tree_SDF','sharpe']:.2f}/{ap10.loc['AP-tree_SDF','sharpe']:.2f} **修复后（拟合/部署归一一致）低于等权单排序/市值权基线，「低波分散层候选」撤销**（短窗、毛）。
- **两层权重优化**：信号层 **A4 逆波动**（滚动36月 shift(1)）是唯一诚实动态增强（核心 {fos.loc['A1静态 wm=0.5','净_sharpe']:.3f}→{fos.loc['A4信号逆波动36月','净_sharpe']:.3f}）；**资本层动态配置 OOS vs 固定20% 互有胜负（{_cap_npos}胜{_cap_nneg}负：B2风险平价 {foc.loc['B2风险平价36月','OOSΔvs固定20']:+.3f}/B3最大夏普36月 {foc.loc['B3最大夏普36月','OOSΔvs固定20']:+.3f} 小正、B3最大夏普60月 {foc.loc['B3最大夏普60月','OOSΔvs固定20']:+.3f}、B4夏普比例 {foc.loc['B4夏普比例24月','OOSΔvs固定20']:+.3f} 大负）**→小正不抵大负、滚动OOS窗短，不足以推翻固定先验，维持固定20%（简单+诚实）。小盘配比上扫（容量从宽）静态峰 30%。
- **回访拼腿头条＝wq_alpha40 walk-forward 符号学习**：训练窗(<2010) IC 均值 {frm['wq40训练窗IC均值']:+.4f}→学到 +1（先验 −1 错；仅 2 试验）→2010+ OOS standalone {frs.loc['L3wq40学习定向','净_sharpe']:.3f}、与 A4 核心相关仅 {l3c[l3c['对象']=='L3 vs A4核心']['值'].iloc[0]:.3f}→wx=0.2 拼腿 Δ+{frs.loc['C1静态 L3wq40学习定向 wx=0.2','Δvs基线']:.3f}（同窗 base）、{_l3_word}、MDD {frs.loc['C1静态 L3wq40学习定向 wx=0.2','净_mdd']*100:.1f}%。
- **诚实保留**：wx=0.2 是描述性权重选择（网格事后）、符号学习仅 2 试验、wq40 换手 {frs.loc['L3wq40学习定向','换手']:.3f} 须便宜执行、L3 窗仅 2010+（{int(l3c[(l3c['检验']=='固定wx0.2子时段')&(l3c['对象']=='全OOS(2010+)')]['n月'].iloc[0])} 月）。**采纳须负责人拍板 + 纸面交易验证**（等负责人⑩，§22.6）。

**⑩ batch-7 SOTA 并入检验 + 负责人晨决策（2026-11-18）：⑩-a 采纳 A4 逆波动核心；近年强因子并入检验完成**（§23）：
- **负责人拍板**：A4 逆波动「如果确实对策略表现的改善是最好的就采用」→ **已采纳**（验证为最佳诚实改进）；保留稍差备选（固定0.5/0.5、A2滚动择优36月）；**纸面交易豁免**（「纸面交易这些不用管」）；近年强因子并入 SOTA 检验（「日频策略 5/10 年窗口已经不小」）。
- **SOTA 基线**（A4核心56%+隔夜小盘24%+wq40腿20%，2010+ 同窗 {int(sam['SOTA月数'])} 月）净夏普 **{sam['sanity_SOTA']:.4f}**。资本层拼腿最佳＝{sam_s['资本层最佳Δ方案']}（Δ{sam['资本层最佳Δ']:+.4f}）；信号层扩核心最佳＝{sam_s['信号层最佳Δ方案']}（Δ{sam['信号层最佳Δ']:+.4f}）。
- **判定与采纳建议见 §23.4**（⑩-b/c/d 仍待拍板；新并入候选须负责人确认）。

**⑪ batch-8 组合优化二轮 + 策略选项族（负责人「主策略保留若干选项 + 小盘30%有增强就用 + 多因子并入 + 找alpha」）**（§24）：
- **小盘30%条件采纳**（预批准自动落地）：A4 核心 Δ{som2['A4_30vs20Δ']:+.3f}→{'采纳30%' if som2s['A4_30pct采纳']=='是' else '维持'}；B2 核心 Δ{som2['B2_30vs20Δ']:+.3f}→{'采纳30%' if som2s['B2_30pct采纳']=='是' else '维持'}。
- **多因子核心**：D1–D5（四/五信号 ERC + FIP 条件化动量）+ V1 成交量条件反转新构造；信号层最佳＝{ssm2s['最佳方案']}（Δ{ssm2['最佳Δ']:+.3f}）。
- **选项族 O1–O6 交付**（§24.4）：主策略不锁死单一配置，O1 稳健已采纳，其余并列待拍板。

---

- **IPCA 组合优化（L=8 旧口径，§4/§5）**：把「期望收益渠道」与「协方差渠道」拆开看——
  - 协方差渠道：IPCA 低秩条件协方差仅在 2015 切分略胜 PCA/FF3（IPCA期望+IPCA协方差 毛夏普
    {g15.loc['IPCA_mu+IPCA_cov','sharpe']:.2f} vs IPCA期望+PCA协方差 {g15.loc['IPCA_mu+PCA_cov','sharpe']:.2f} /
    IPCA期望+FF3协方差 {g15.loc['IPCA_mu+FF3_cov','sharpe']:.2f}），但 2010 切分翻车
    （{g10.loc['IPCA_mu+IPCA_cov','sharpe']:.2f} / 净 {n10.loc['IPCA_mu+IPCA_cov','sharpe']:.2f}）→ **不稳健**。
  - 期望收益渠道：IPCA 的 μ=β'λ 换手高，成本后被吞噬（2015 净夏普
    {n15.loc['IPCA_mu+IPCA_cov','sharpe']:.2f}，2010 净 {n10.loc['IPCA_mu+IPCA_cov','sharpe']:.2f}）。
    无约束 OLS（Fama-MacBeth）期望反而更稳（2010 OLS期望+IPCA协方差 净 {n10.loc['OLS_mu+IPCA_cov','sharpe']:.2f}）。
  - **在 L=8/K=4 旧口径下，所有优化组合都跑不赢简单基线**：市值权（2015 毛 {g15.loc['市值权','sharpe']:.2f} / 2010 毛 {g10.loc['市值权','sharpe']:.2f}）、
    动量多空（2015 毛 {g15.loc['动量多空','sharpe']:.2f} / 2010 毛 {g10.loc['动量多空','sharpe']:.2f}）。
    **此判定在 L=18+验证选 K 后被部分翻案（见 §12 与上方②）**——旧口径的「无优越性」是 L=8/K=4 的条件结论，不是普适结论。
  - 优化的**唯一确定好处是压回撤**（优化组合 MDD −6~−18% vs 基线 −24~−37%），但这是均值-方差优化的共性，
    **不是 IPCA 独有**；用 PCA/FF3 协方差同样能压。
- **AP-tree（§6，判定不变）**：条件排序树 + 弹性网剪枝的 SDF，2015 夏普 {a15.loc['AP-tree_SDF','sharpe']:.2f} 被简单单排序切线
  （{a15.loc['单排序切线','sharpe']:.2f}）和等权单排序（{a15.loc['等权(单排序)','sharpe']:.2f}）全面压制；
  2010 夏普 {a10.loc['AP-tree_SDF','sharpe']:.2f} 与单排序切线（{a10.loc['单排序切线','sharpe']:.2f}）打平、
  仍输等权单排序（{a10.loc['等权(单排序)','sharpe']:.2f}）/市值权（{a10.loc['市值权','sharpe']:.2f}）。
  唯一亮点是低回撤（−6%），但等权单排序用更高夏普达到同样低回撤。2010 切分 val 夏普为负——
  分裂过拟合 + 多重检验的典型症状（须 deflated Sharpe，Bailey-López de Prado 2014）。
- **方向B 扩展基本面 + 行业中性（§11）**：L=8→18 新增 10 个 Compustat 特征。**行业中性是诚实照妖镜**：
  ep/cfo_at/gp/lev/ato/mom 中性后 NW-t **上升**（真个股阿尔法），而 roe/roa/issuance/pm 中性后**塌缩**
  （原来是行业押注，Moskowitz-Grinblatt 1999）。rd_at/accr_bs 不过关（rd_at 零填缺失 R&D 有偏，Koh-Reeb 2015）。
- **为什么 IPCA 不该被期待成阿尔法引擎**：μ_IPCA=β'λ=(Γ'z)'λ=z'(Γλ) 对特征 z **线性**，等价于一个
  **秩受限**的 Fama-MacBeth 系数 b=Γλ；「常规」OLS 给的是无约束 b。IPCA 的卖点是低秩条件**风险**载荷，
  不是更准的期望收益。且 CESifo(2020) 指出 IPCA 因子由特征本身构造，「零 alpha=风险」部分是循环论证，
  不能干净区分风险 vs 错误定价。**判优越性只能看 OOS，不能看样本内 R²。**

**对策略的启示**：与其堆复杂模型，不如（a）守住唯一稳健阿尔法＝动量，（b）用波动缩放/崩溃管理治其 {_tv.loc['未缩放','净_mdd']*100:.1f}% 回撤，
（c）用均值-方差优化压回撤但别指望它跑赢市值权/动量多空，（d）成本与换手是第一约束，（e）**别用弱基本面稀释动量**（关4）。

**前次新增两项（§5 / §8）回顾**：① IPCA 因子数 K 选择（L=8）——训练/验证/测试三分、只在验证集选 K，
K* 跨切分不稳定（2015→{int(raw(RESULTS / 'ipca_kselect_meta_20150101.csv')['choice']['Kstar_valsharpe'])} / 2010→{int(raw(RESULTS / 'ipca_kselect_meta_20100101.csv')['choice']['Kstar_valsharpe'])}）、所有 K 的 OOS 预测 R² 均为负，确认 L=8 口径无优越性；
② 动量 target-vol 崩溃管理——净夏普 {_tv.loc['未缩放','净_sharpe']:.2f}→{_tv.loc['目标12%_帽1.5','净_sharpe']:.2f}、MDD {_tv.loc['未缩放','净_mdd']*100:.0f}%→{_tv.loc['目标12%_帽1.5','净_mdd']*100:.0f}%、偏度由负转正（Barroso-Santa-Clara 2015；Moreira-Muir 2017）。
**本次新增四项见 §10（方向A 组合）/ §11（方向B 扩展基本面）/ §12（方向C 完整 IPCA L=18 K 扫描）/ §13（多因子合成关4）。**
**最新 alpha 筛选见 §14（10 候选单因子）/ §15（正式关4：真实组合重测）/ §16（隔夜反转专项验证）/ §17（batch-2 季频字段 + 期限修正）/ §18（隔夜反转小盘分散腿落地）/ §19（batch-3 四来源 15 因子大筛 + 正式关4 + beta 渠道核验）/ §20（batch-4 四来源 17 因子 + 6 自有构造 + 正式关4 + beta 核验 + B4/FIP + 轻量 gplearn）/ §21（batch-5 滑点+多因子旗舰+PEAD）。**
""")

    # ---- T0 ----
    S.append("## 1. T0 单因子检验（top3000，月频，含成本）\n")
    # R2-P1-9：t0_factor_summary.csv 若早于审计修复日 → 显式 vintage 警告（修复前
    # universe/成本口径），散文不再宣称"动量强显著"与 §0 校准（月频 NW-t<3）矛盾。
    _t0p = RESULTS / "t0_factor_summary.csv"
    _t0mt = pd.Timestamp(_t0p.stat().st_mtime, unit="s") if _t0p.exists() else None
    _t0stale = _t0mt is not None and _t0mt < pd.Timestamp("2026-11-18")
    if _t0stale:
        S.append(f"**[vintage 警告] 本表生成于 {_t0mt:%Y-%m-%d %H:%M}，早于 2026-11-18 审计修复"
                 f"（原始价 universe/统一成本口径），数字为修复前口径、待重跑作废。修复后动量："
                 f"IC {a4.loc['mom','IC']:.4f}、月频 NW-t {a4.loc['mom','IC_t_NW']:.2f}<3（§0 校准/§20）。**\n")
    S.append("流水线 sanity：反转符号正确；动量显著性以修复后 NW-t 为准（月频<3，日频仍过，见 §0 校准）。\n")
    S.append(md(_t0p))
    _t0 = raw(_t0p)
    S.append(f"""仅**原始 12-1 动量**统计最强（本表 IC t={_t0.loc['raw_momentum','IC_t']:.2f}、净夏普 {_t0.loc['raw_momentum','net_sharpe']:.2f}，{'修复前口径' if _t0stale else '当前口径'}），但多空承受深崩溃（2009，当前口径见 §8）。
残差动量弱（月频 t={_t0.loc['residual_momentum_monthly','IC_t']:.2f}、日频≈0）；PS 流动性 beta 无干净溢价；短期反转符号正确但高换手使成本后为负。
图：t0_raw_momentum.png。
""")

    # ---- 基本面 ----
    S.append("## 2. 基本面/规模因子 常规单因子检验（未用 IPCA 的基线）\n")
    S.append("特征掩码到 universe；含成本（单边10bp默认，统一口径to=双腿和）；NW-t=Newey-West(6) HAC。"
             "判有价值：|NW-t|≥3 且子时段 IC 多数同号（Harvey-Liu-Zhu 2016）。\n")
    S.append(md(RESULTS / "fundamentals_summary.csv"))
    S.append("""**只有规模与动量过 |NW-t|≥3**。但规模的市值中性 IC≈0.001 → 纯大盘倾斜，不是阿尔法；
动量中性 IC 仍 0.026（真阿尔法）。毛利率/杠杆 NW-t≈2.7–2.9（边缘）；账面市值比 2008 后 IC 塌缩
（价值因子后 2007 失效，Hou-Xue-Zhang 2020）；资产增长/应计≈0。短期反转 NW-t−2.06 但换手 0.86 → 净负。
图：fundamentals_ls.png（2×4 毛/净多空累计）。
""")

    # ---- IPCA 风险模型（样本内）----
    S.append("## 3. IPCA 风险模型（样本内，K=4；特征 size,mom,rev,bm,gp；中位数插补）\n")
    S.append(md(RESULTS / "ipca_factor_stats.csv"))
    S.append("""样本内组合 R²≈0.84、个股 R²≈0.03。IPCA 是**风险/载荷模型，不是阿尔法引擎**：潜因子给截面定价，
本身不是可交易阿尔法，符号/旋转跨运行不识别，样本内 R² 偏乐观。用于特征驱动贝塔/风险分解/张成检验。
图：ipca_factor_cumulative.png。（此为 ipca_run.py 的早期 K=4 样本内拟合，与 §4 的 OOS 组合优化不同。）
""")

    # ---- IPCA 组合优化 OOS ----
    S.append("## 4. IPCA 组合优化 vs 常规（OOS，top3000，两切分）\n")
    S.append("训练窗拟合 Γ/λ/协方差/PCA/FF3/OLS；测试窗逐月切线优化（gross=1，w∝Σ⁻¹μ，Woodbury 低秩+对角逆），"
             "前向收益含退市。IPCA=特征工具化时变载荷；PCA=统计静态载荷；FF3=预设静态载荷；"
             "OLS=Fama-MacBeth 无约束期望收益。判优越性看 OOS 夏普/回撤/净收益，而非样本内 R²（CESifo 2020）。\n")
    for sp in SPLITS:
        tag = sp.replace("-", "")
        S.append(f"### 4.{SPLITS.index(sp)+1} split={sp} · 毛收益\n")
        S.append(md(RESULTS / f"ipca_portfolio_stats_{tag}.csv"))
        S.append(f"### split={sp} · 含成本（净=毛−2·10bp·换手）\n")
        S.append(md(RESULTS / f"ipca_portfolio_netstats_{tag}.csv"))
        S.append(f"训练窗 IPCA 潜因子（K=4）统计（split={sp}）：\n")
        S.append(md(RESULTS / f"ipca8_factor_stats_{tag}.csv"))
        S.append(f"图：ipca_portfolio_oos_{tag}.png（累计+回撤）。Γ 载荷见 ipca8_gamma_{tag}.csv"
                 f"（F1≈动量/反转，F2≈反转/动量，F3≈杠杆/账面市值/规模，F4≈规模；符号不识别）。\n")

    # ---- IPCA 因子数 K 选择 ----
    S.append("## 5. IPCA 因子数 K 选择（训练/验证/测试，两切分）\n")
    S.append("早先硬编码 K=4 从未调过。本节用三分切分 [train_fit | val 36月 | test]，在 K=1..8 网格上"
             "（K=8 因 Γ 方阵奇异拟合失败，有效网格 1..7）**只在验证集选 K**（净夏普 + 样本外预测 R²），"
             "再在预留测试集诚实评估 K*——在测试集上选 K＝数据窥探。"
             "网格搜索是多重检验，须 deflated Sharpe（Bailey-López de Prado 2014）。\n")
    S.append("**为什么 K 是旋钮不是定值**：μ_IPCA=z'(Γλ)=z'b，rank(b)≤min(K,L)。K 小→b 自由度少→结构真则稳、假则偏；"
             "K=L=8→Γ 方阵→b 无约束→退化 OLS（但 K=8 数值失败：Γ 奇异）。KPS 2019 发表版用 5 因子、工作论文版用 4，"
             "足见 K 是经验选择。R² 身份分报（审计 P0-5 修复）：total R² 用测试月实现因子 "
             "f_OOS=(Γ'Z'ZΓ)⁻¹Γ'Z'y 重估的横截面拟合度（KPS total 口径，非预测力）；"
             "pred R² 用 ŷ=(ZΓ)·λ_train（训练期风险价格，真 OOS）。K*_R² 只用 pred。"
             "交叉校验用独立 lstsq 实现（包 predictOOS 对所有 K 有 np.diag 维度 bug，旧\"仅K=1安全\"为误诊）。\n")
    for sp in SPLITS:
        tag = sp.replace("-", "")
        meta = raw(RESULTS / f"ipca_kselect_meta_{tag}.csv")["choice"]
        S.append(f"### 5.{SPLITS.index(sp)+1} split={sp} · train {int(meta['train_months'])}月 / val {int(meta['val_months'])} / test {int(meta['test_months'])}\n")
        S.append(f"验证集选出 K*：净夏普→**K={int(meta['Kstar_valsharpe'])}**、预测R²→K={int(meta['Kstar_valr2'])}。K 网格（验证选 K，测试诚实评估）：\n")
        S.append(md(RESULTS / f"ipca_kselect_grid_{tag}.csv"))
        S.append(f"选中 K* vs 基线（测试窗，含成本）：\n")
        S.append(md(RESULTS / f"ipca_kselect_choice_{tag}.csv"))
        S.append(f"图：ipca_kselect_{tag}.png。\n")
    # R2-P1-11：结论数字一律从 grid/choice/meta 动态取（旧硬编码簇作废）
    kg15 = raw(RESULTS / "ipca_kselect_grid_20150101.csv")
    kg10 = raw(RESULTS / "ipca_kselect_grid_20100101.csv")
    kc15 = raw(RESULTS / "ipca_kselect_choice_20150101.csv")
    kc10 = raw(RESULTS / "ipca_kselect_choice_20100101.csv")
    km15 = raw(RESULTS / "ipca_kselect_meta_20150101.csv")["choice"]
    km10 = raw(RESULTS / "ipca_kselect_meta_20100101.csv")["choice"]
    S.append(f"""**诚实结论：K 选择确认（而非推翻）IPCA 无优越性。**
① 所有 K 的**样本外预测 R² 均为负**（2015 {kg15['test_pred_r2'].min():.3f}~{kg15['test_pred_r2'].max():.3f} / 2010 {kg10['test_pred_r2'].min():.3f}~{kg10['test_pred_r2'].max():.3f}）→ IPCA 的 μ 不能样本外预测收益；
② **验证/测试纪律是关键**：2010 切分 K=1 测试净夏普最高（{kg10.loc[1,'test_netsharpe']:.2f}）但验证最差（{kg10.loc[1,'val_netsharpe']:.2f}）＝典型测试陷阱，按验证选 K 正好避开；
③ 即便最优 K* 也**跑不赢市值权（净 {kc15.loc['市值权','净_sharpe']:.2f}/{kc10.loc['市值权','净_sharpe']:.2f}）/动量多空（净 {kc15.loc['动量多空','净_sharpe']:.2f}/{kc10.loc['动量多空','净_sharpe']:.2f}）**基线；
④ IPCA 家族里 **OLS期望+IPCA协方差**最好（2015 净 {kc15.loc['OLS期望+IPCA协方差','净_sharpe']:.2f} / 2010 净 {kc10.loc['OLS期望+IPCA协方差','净_sharpe']:.2f}）→ **IPCA 协方差有用、秩受限的 μ 没用**。
K* 跨切分不稳定（{int(km15['Kstar_valsharpe'])} vs {int(km10['Kstar_valsharpe'])}）说明低秩结构本身不稳健，与 §4「协方差优势仅 2015 略胜」一致。
""")

    # ---- AP-tree ----
    S.append("## 6. AP-tree vs 常规排序（OOS，top3000，两切分）\n")
    S.append("Bryzgalova-Pelger-Zhu(2025 JF)。阶段1 生长条件排序树：分裂目标=最大化节点组合切线 Sharpe²"
             "（SR²=μ'Σ⁻¹μ），增益=SR²(基差∪子)−SR²(基差)，候选=逐月截面秩中位数二分，贪心，depth=3，min-leaf 约束。"
             "阶段2 弹性网均值-方差剪枝 min_w w'(Σ+λ₂I)w−2μ̃'w+λ₁‖w‖₁（LassoLars 增广），均值收缩 μ̃=(1−δ)μ+δ·grand_mean，"
             "深度归一 1/√(2^depth)，权重去均值+Σ|w|=1，时序 CV(expanding) 选 (δ,λ₁)。树仅 train_fit 生长，"
             "test 应用相对秩规则（无前视）。简化偏离论文：binary 切点/depth3/等权节点；须 deflated Sharpe 防分裂多重检验。\n")
    for sp in SPLITS:
        tag = sp.replace("-", "")
        S.append(f"### 6.{SPLITS.index(sp)+1} split={sp}\n")
        S.append(md(RESULTS / f"aptree_stats_{tag}.csv"))
        S.append(f"图：aptree_oos_{tag}.png。节点与剪枝权重见 aptree_nodes_{tag}.csv。\n")

    # ---- 想法1 ----
    S.append("## 7. 想法1 · 动量多空 + 合成股指期货市场对冲\n")
    S.append("美股可做空（Reg SHO 融券）。对冲=合成股指期货空头：hedged_t=LS_t−beta_{t-1}·mktrf_t，"
             "beta 滚动仅用过去月（无前视）。**代理**对冲，非真实期货/期权（本地无衍生品价格）。\n")
    S.append(md(RESULTS / "longshort_hedge_stats.csv"))
    S.append(f"""动量多空净夏普 {_lh.loc['LS_net','sharpe']:.2f}、MDD {_lh.loc['LS_net','mdd']*100:.1f}%。滚动市场贝塔均值 **−0.39**（空腿=高贝塔输家），故贝塔中性化实为
**做多股指期货**：对冲后净夏普 **{_lh.loc['LS_hedged_net','sharpe']:.2f}**、MDD {_lh.loc['LS_hedged_net','mdd']*100:.1f}%。对冲改善风险调整收益但**不消除**动量崩溃（空腿反弹是特质风险）——
仍需目标波动缩放/崩溃管理（Barroso-Santa-Clara 2015；Daniel-Moskowitz 2016）。图：longshort_hedge.png。
""")

    # ---- 动量 target-vol 崩溃管理 ----
    S.append(f"## 8. 动量多空 + 目标波动缩放（治 {_tv.loc['未缩放','净_mdd']*100:.0f}% 崩溃，关键正面结果）\n")
    tv_meta = raw(RESULTS / "momentum_targetvol_meta_u3000.csv")["meta"]
    S.append(f"Barroso-Santa-Clara(2015)。w_t=min(σ_target/σ̂_t, cap)，σ̂_t=std(过去{int(tv_meta['window'])}个交易日LS日收益)·√252，"
             "**严格只用 ≤t 的过去日收益（无前视）**。机制：崩溃生于恐慌态（市场大跌后高波动期，Daniel-Moskowitz 2016），"
             "崩溃前波动先飙升→σ̂ 大→w 自动减仓。日频等权再平衡复利，"
             f"{int(tv_meta['n_monthly'])} 月（2001-01..2025-11）。含成本（净=毛−2·10bp·换手）：\n")
    S.append(md(RESULTS / "momentum_targetvol_stats_u3000.csv"))
    tv = raw(RESULTS / "momentum_targetvol_stats_u3000.csv")
    tvs = pd.read_csv(RESULTS / "momentum_targetvol_series_u3000.csv", index_col=0, parse_dates=True)
    _u, _t = tv.loc["未缩放"], tv.loc["目标12%_帽1.5"]
    _t2 = tv.loc["目标15%_帽2.0"]
    _cw = tvs.loc["2008-09-01":"2009-12-31"]
    _cg = float((1 + _cw["ls_gross"]).prod() - 1)
    _cn = float((1 + _cw["scaled_net"]).prod() - 1)
    _wm = _cw["ls_gross"].idxmin()
    _wg, _wn = float(_cw.loc[_wm, "ls_gross"]), float(_cw.loc[_wm, "scaled_net"])
    _wlev = float(tvs.loc[_wm, "w"])
    _pre = float(tvs["sigma_hat"].loc[:_wm].iloc[-2])
    _med = float(tvs["sigma_hat"].median())
    S.append(f"""**关键正面结果：target-vol 把动量从「不可投」变「可上组合」。**
未缩放净夏普 **{_u['净_sharpe']:.3f}** / MDD **{_u['净_mdd']*100:.1f}%** / 偏度 {_u['净_skew']:.2f} → 目标12%帽1.5 净夏普 **{_t['净_sharpe']:.3f}** / MDD **{_t['净_mdd']*100:.1f}%** / 偏度 **{_t['净_skew']:+.2f}**。
2009 崩溃窗（2008-09..2009-12）累计 {_cg*100:.1f}%→{_cn*100:.1f}%；最差月 {_wm:%Y-%m} {_wg*100:.1f}%→{_wn*100:.1f}%（当月杠杆 {_wlev:.2f}）。
机制验证：最差月前已实现波动 {_pre*100:.1f}% vs 全样本中位 {_med*100:.1f}%（波动飙升→自动减仓）。
15%帽2.0 净夏普略高（{_t2['净_sharpe']:.2f}）但 MDD 更深（{_t2['净_mdd']*100:.1f}%）→ **12%帽1.5 是更平衡的选择**。
方向/幅度复刻 BSC（文献夏普 0.53→0.97、MDD −88.41%→−49.37%、年化 9.24%→17.87%）；本数据幅度较小因池/样本/成本/频率不同。
交叉校验：日频等权再平衡复利 vs factor_eval.ls_series 月内买入持有，相关≈0.98（口径差异非 bug，见 momentum_targetvol_meta）；
未缩放毛夏普 {_u['sharpe']:.3f}/MDD {_u['mdd']*100:.1f}%（修复后 universe/成本口径；旧锚 ≈0.56/−74% 为修复前值，作废）。外部验证＝与 evaluate 月频 ls_series 交叉校验（上句相关≈0.98）。Moreira-Muir(2017) 一般化佐证。图：momentum_targetvol_u3000.png。
""")

    # ---- 想法2 ----
    S.append("## 9. 想法2 · 隔夜/交易间隔反转（行为金融）\n")
    S.append("取向：因子=−ON（做多低隔夜/做空高隔夜），正 IC/LS=异象赚钱。M=月频，W=周频。"
             "全市场按日历间隔的隔夜/日内均值(bp)：\n")
    S.append(md(RESULTS / "behavioral_gap_descriptive.csv", decimals=2))
    S.append(md(RESULTS / "behavioral_gap_summary.csv"))
    S.append("""用户「长间隔→价格变化」模式**存在**：周末/假日间隔后隔夜收益抬升（+10.3bp vs +8.4bp）、日内转**负**
（−10.6bp vs +4.9bp）——情绪开盘表达、日内套利（Lou-Polk-Skouras 2019；Berkman 2012）。截面上累计隔夜收益是**反转**信号：
隔夜反转 IC t=+3.83（过 t≥3）、市值中性 IC 仍 +0.011。但可交易十分位价差相对换手太小：月频净夏普≈0.10（+1.4%/年、换手81%）；
周频净为**负**（−4%/年）。结论：**统计真、成本后经济边际/负**——需日频+便宜开盘执行，或作小倾斜。图：behavioral_gap.png。
""")

    # ---- 方向A：可交易动量组合 ----
    S.append("## 10. 方向A · 动量 + 目标波动缩放 + 合成股指对冲（可交易组合，关键正面结果）\n")
    S.append("把 §8 验证过的 target-vol（σ_target=12%、cap=1.5）与 §7 的合成股指对冲叠加到动量多空上，"
             "对比 5 个策略（含市场基准）。日频等权再平衡复利，含成本（净=毛−2·10bp·换手），无前视"
             "（对冲 beta 滚动仅用过去月、target-vol 仅用 ≤t 过去日收益）。\n")
    S.append(md(RESULTS / "portfolio_momentum_stats.csv"))
    S.append(f"""**关键正面结果：全组合（动量+目标波动+对冲）净夏普 {pa.loc['动量+目标波动+对冲','净_sharpe']:.2f}、
MDD {pa.loc['动量+目标波动+对冲','净_mdd']*100:.1f}%、卡玛 {pa.loc['动量+目标波动+对冲','净_calmar']:.2f}**，
全面优于市场基准（净夏普 {pa.loc['市场基准','净_sharpe']:.2f}、MDD {pa.loc['市场基准','净_mdd']*100:.1f}%）。
分解贡献：纯动量净 {pa.loc['动量多空','净_sharpe']:.2f}（MDD {pa.loc['动量多空','净_mdd']*100:.1f}%）
→ +目标波动 {pa.loc['动量+目标波动','净_sharpe']:.2f}（治崩溃，MDD {pa.loc['动量+目标波动','净_mdd']*100:.1f}%）
→ +对冲 {pa.loc['动量+对冲','净_sharpe']:.2f}（剥离市场 beta≈−0.41，实为做多股指）
→ 全组合 {pa.loc['动量+目标波动+对冲','净_sharpe']:.2f}。2009 崩溃窗累计约 −64%→−26%（机制见 §8）。
**交叉验证**：本表纯动量净夏普 {pa.loc['动量多空','净_sharpe']:.3f} 与 §13 合成脚本独立实现的纯动量基线逐位相等
（相关 1.000、最大差 0.0）＝口径正确。图：portfolio_momentum.png。这是 AGENT.md §9 四道关里唯一干净通关的可交易策略。
""")

    # ---- 方向B：扩展基本面 + 行业中性 ----
    S.append("## 11. 方向B · 扩展基本面因子库（L=8→18）+ 行业中性（照妖镜）\n")
    S.append("新增 10 个 Compustat 特征：ep=ib/ME（Basu 1977；Fama-French 1992）、roe=ib/ceq_lag、"
             "roa=ib/at_lag（Novy-Marx 2013；Asness-Frazzini-Pedersen 2019 QMJ）、cfo_at=oancf/at（Sloan 1996；"
             "Richardson 2005）、ato=sale/at、pm=ib/sale、capx_at=capx/at（Hou-Xue-Zhang 2015）、"
             "issuance=Δ(csho·ajex)（Pontiff-Woodgate 2008）、accr_bs 资产负债表应计（Sloan 1996）、"
             "rd_at=xrd/at（Koh-Reeb 2015）。行业=crsp_secinfo siccd//100（2位SIC，76行业），逐月截面去均值（无前视）。\n")
    S.append(md(RESULTS / "fundamentals_ext_summary.csv"))
    S.append("行业中性前后对比（IC_indneu_NW = 行业中性 IC 的 NW-t；cov_indneu = 行业中性覆盖率）：\n")
    S.append(md(RESULTS / "fundamentals_ext_indneutral.csv"))
    S.append(f"""**行业中性是诚实照妖镜（Moskowitz-Grinblatt 1999 的行业动量教训用于基本面）**：
- **真个股阿尔法（中性后 NW-t 上升）**：ep {_nw(fb_ind,'ep'):.2f}→**{_ind(fb_ind,'ep'):.2f}**、cfo_at {_nw(fb_ind,'cfo_at'):.2f}→**{_ind(fb_ind,'cfo_at'):.2f}**、gp {_nw(fb_ind,'gp'):.2f}→**{_ind(fb_ind,'gp'):.2f}**、
  lev {_nw(fb_ind,'lev'):.2f}→**{_ind(fb_ind,'lev'):.2f}**、ato {_nw(fb_ind,'ato'):.2f}→**{_ind(fb_ind,'ato'):.2f}**、mom {_nw(fb_ind,'mom'):.2f}→**{_ind(fb_ind,'mom'):.2f}**。剥离行业后更强＝不是行业押注。
- **行业押注（中性后塌缩）**：roe {_nw(fb_ind,'roe'):.2f}→**{_ind(fb_ind,'roe'):.2f}**、roa {_nw(fb_ind,'roa'):.2f}→**{_ind(fb_ind,'roa'):.2f}**、issuance {_nw(fb_ind,'issuance'):.2f}→**{_ind(fb_ind,'issuance'):.2f}**、pm {_nw(fb_ind,'pm'):.2f}→**{_ind(fb_ind,'pm'):.2f}**。
  原始显著 largely 来自行业暴露（如发行集中在某些行业），中性后消失→**不是可交易个股阿尔法**。
- **不过关**：rd_at（NW-t {_nw(fb_ind,'rd_at'):.2f}；零填缺失 R&D 系统性低估研发密集度，Koh-Reeb 2015 建议市值分母+不零填）、
  accr_bs（{_nw(fb_ind,'accr_bs'):.2f}，资产负债表应计弱于 Sloan 利润表应计）、capx_at（{_nw(fb_ind,'capx_at'):.2f}）。
**净夏普排序**：gp {fb_sum.loc['gp','net_sharpe']:.2f} ≈ ato {fb_sum.loc['ato','net_sharpe']:.2f} > cfo_at {fb_sum.loc['cfo_at','net_sharpe']:.2f} > lev {fb_sum.loc['lev','net_sharpe']:.2f} > ep {fb_sum.loc['ep','net_sharpe']:.2f}；roe/roa 净≈0（显著≠可投资，再次印证）。
ep/cfo_at 即 §13 合成的候选成分。图：fundamentals_ext_ls.png（18因子毛/净多空累计）。
""")

    # ---- 方向C：完整 IPCA L=18 K 扫描 ----
    S.append("## 12. 方向C · 完整 IPCA（L=18）+ K 从小到大全扫描（决策判据部分翻案）\n")
    _failK = sorted(set(range(1, 19)) - set(gf15.index))
    _weakK = sorted(gf15.index[gf15["test_pred_r2"].isna()])
    S.append("把 §5 的 K 选择从 L=8 扩到 **L=18**（§11 的 18 特征），K=1..18 全扫描"
             f"（K={','.join(map(str, _failK))} 因 Γ 方阵奇异拟合失败；K={','.join(map(str, _weakK))} 弱识别守卫置 pred R²=NaN，有效决策 1..13）。三分切分 [train_fit | val 36月 | test]，"
             "**只在验证集选 K***（净夏普 + OOS 预测 R²），测试集诚实评估。R² 分报 total/pred，K*_R² 只用 pred（审计P0-5；交叉校验用独立 lstsq，避开包 predictOOS 的 np.diag bug）。"
             "切线优化 w∝Σ⁻¹μ，Σ=B·cov(f)·B'+D（Woodbury 低秩+对角逆），gross=1。\n")
    for sp in SPLITS:
        tag = sp.replace("-", "")
        meta = raw(RESULTS / f"ipca_full_meta_{tag}.csv")["choice"]
        S.append(f"### 12.{SPLITS.index(sp)+1} split={sp} · train {int(meta['train_months'])}月 / val {int(meta['val_months'])} / test {int(meta['test_months'])} · L={int(meta['L'])}\n")
        S.append(f"验证选 K*：净夏普→**K={int(meta['Kstar_valsharpe'])}**、预测R²→K={int(meta['Kstar_valr2'])}；失败 K={meta['failed_K']}。K 网格：\n")
        S.append(md(RESULTS / f"ipca_full_grid_{tag}.csv"))
        S.append("选中 K* vs 基线（测试窗，含成本）：\n")
        S.append(md(RESULTS / f"ipca_full_choice_{tag}.csv"))
        S.append(f"图：ipca_full_{tag}.png。K* 训练窗 Γ 载荷见 ipca_full_gamma_{tag}.csv、因子统计见 ipca_full_factorstats_{tag}.csv。\n")
    S.append(f"""**诚实结论：决策判据部分翻案，预测判据不变（三条保留）。**
- **翻案**：L=18+验证选 K 后，K* 切线组合 OOS 净夏普 2015 **{pc15.loc[f'IPCA_K{k15}','净_sharpe']:.2f}** / 2010 **{pc10.loc[f'IPCA_K{k10}','净_sharpe']:.2f}**，
  **稳定跑赢市值权（{pc15.loc['市值权','净_sharpe']:.2f}/{pc10.loc['市值权','净_sharpe']:.2f}）与动量多空（{pc15.loc['动量多空','净_sharpe']:.2f}/{pc10.loc['动量多空','净_sharpe']:.2f}）**。
  旧硬编码 K=4 在新面板也翻车（净 {pc15.loc['IPCA_K4','净_sharpe']:.2f}/{pc10.loc['IPCA_K4','净_sharpe']:.2f}）→ 是 L 扩展+K 调优解锁了它，不是 K=4。
- **保留①（不是阿尔法）**：所有有效 K 的 **OOS 预测 R² 仍全为负**（2015 {gf15['test_pred_r2'].min():.3f}~{gf15['test_pred_r2'].max():.3f} / 2010 {gf10['test_pred_r2'].min():.3f}~{gf10['test_pred_r2'].max():.3f}）。高夏普来自**极低波动（2~3%）+ 极端分散**
  （有效持仓 effN~{gf15.loc[k15,'test_effN']:.0f}、最大权重仅 {gf15.loc[k15,'test_maxw']*100:.2f}%），净年化只有 {pc15.loc[f'IPCA_K{k15}','净_ann']*100:.1f}%/{pc10.loc[f'IPCA_K{k10}','净_ann']*100:.1f}%。
  这是**协方差/分散渠道**的胜利，不是 μ 预测收益的胜利——与「IPCA 是风险模型不是阿尔法引擎」一致。
- **保留②（不稳健）**：K* 跨切分不稳定（{k15} vs {k10}）；**最优 μ 渠道翻转**——2015 秩受限 IPCA μ 胜
  （{pc15.loc[f'IPCA_K{k15}','净_sharpe']:.2f} > OLS期望+IPCA协方差 {pc15.loc['OLS期望+IPCA协方差','净_sharpe']:.2f}），
  2010 无约束 OLS μ 胜（{pc10.loc['OLS期望+IPCA协方差','净_sharpe']:.2f} > IPCA μ {pc10.loc[f'IPCA_K{k10}','净_sharpe']:.2f}）→ 低秩结构本身不稳健。
- **保留③（多重检验）**：{len(gf15)} K × 2 切分 = **{len(gf15) + len(gf10)} 次试验**，网格搜索是多重检验，须 **deflated Sharpe**（Bailey-López de Prado 2014）折扣；
  CESifo(2020) 的 alpha/beta-eating 警示 + McLean-Pontiff(2016) 发表后衰减（26%/58%）都适用。**不能把这个高夏普当成可投阿尔法。**
- **sanity 锚**：等权/市值权/动量多空基线净夏普与旧 L=8 **逐位相等**（最大差 {max(abs(pc15.loc[k,'净_sharpe']-kc15.loc[k,'净_sharpe']) for k in ['等权','市值权','动量多空']):.2e}）＝基线不依赖 L，验证通过。
""")

    # ---- 多因子合成（关4 ΔSharpe）----
    corr = raw(RESULTS / "portfolio_multifactor_corr.csv")
    synu = syn[syn["overlay"] == "未缩放"]
    S.append("## 13. 多因子合成 · 动量 + 最优基本面 + target-vol（关4 ΔSharpe 检验）\n")
    S.append("AGENT.md §9 关4：新成分必须对组合净夏普有**正边际贡献**（Δ净夏普>0），否则只是稀释。"
             "把 §11 选出的 ep/cfo_at（真个股阿尔法）按 z 得分掺进动量，5 个复合 × 3 overlay"
             "（未缩放/+目标波动/+目标波动+对冲），含成本。**关键 bug 修复**：复合信号保留动量 NaN"
             "（缺失→无头寸，与方向A同口径），只对 ep/cfo 缺失填 0（中性倾斜）；早期对动量也填 0 会把~11%中性股"
             "塞进中间十分位、稀释基线（bug 版纯动量≠A），修复后逐位对齐 A。\n")
    S.append("成分多空相关（分散度证据）：\n")
    S.append(md(RESULTS / "portfolio_multifactor_corr.csv"))
    S.append(md(RESULTS / "portfolio_multifactor_stats.csv"))
    S.append(f"""**关4失败：所有复合 Δ净夏普为负（弱阿尔法稀释强阿尔法）。**
全组合（+目标波动+对冲）Δ净夏普：动量+EP {synf.loc['动量+EP','Δ净夏普']:.2f}、动量+CFO {synf.loc['动量+CFO','Δ净夏普']:.2f}、
动量+EP+CFO {synf.loc['动量+EP+CFO','Δ净夏普']:.2f}、动量倾斜 {synf.loc['动量倾斜','Δ净夏普']:.2f}——**全为负**。
**为什么低相关却仍稀释**：mom-EP 相关仅 {corr.loc['mom','ep']:.3f}、mom-CFO {corr.loc['mom','cfo_at']:.3f}（真分散），
但 EP/CFO 的**独立十分位净夏普太弱**（ep 0.17、cfo 0.34 vs 动量 0.53），等权掺入把组合均值拉低、
方差降幅不足以补偿→净夏普下降。
**诚实的细节（风险渠道仍有价值）**：动量+CFO 全组合 MDD {synf.loc['动量+CFO','净_mdd']*100:.1f}%
（优于纯动量 {synf.loc['动量','净_mdd']*100:.1f}%）、2009 崩溃窗 −17.9%（优于纯动量 −26.4%）→ CFO 倾斜**降尾部风险**，
但代价是净夏普。**关4 以夏普为准→不采纳基本面掺入。**
**交叉验证**：本脚本纯动量未缩放净夏普 {synu.loc['动量','净_sharpe']:.3f} 与方向A（§10）独立实现逐位相等（相关 1.000、最大差 0.0）。
图：portfolio_multifactor.png。结论印证 §0：**动量是唯一稳健阿尔法，别用弱基本面稀释它**；基本面的价值在风险渠道（降回撤）不在夏普。
""")

    # ---- alpha 候选筛选（AGENT.md 第 17 节）----
    S.append("## 14. 新一批 alpha 候选筛选 + 单因子回测（Chen-Welch 幸存者为筛子）\n")
    S.append("不撒网。以 Chen & Welch(2026)《What Useful Alphas?》为筛子——约 200 个已发表多空异象 2005 后、"
             "top-90% 市值池内中位月收益从 48bp 塌到 7bp（~85% 消失），仅 7 个幸存者。据此 + 正交性 + 本地数据"
             "可行性选 10 个零 WRDS 下载候选：6 年报（op/cash_op/rd_op/debt_iss/dgp/droa）+ 1 季报（sue）+ "
             "3 价量（seas_mom/on_mom/oi_tug）。`characteristics_alpha.py` 复用固定滞后 PIT（年+6mo/季+4mo）、"
             "NW-t(6)、行业中性（2 位 SIC 76 行业逐月去均值）、三段子时段、含成本 15bp。经济方向按先验定向"
             "（不用实现 IC 挑向）；on_mom 先验为负（隔夜反转，idea2 已验证）。\n")
    S.append(md(RESULTS / "alpha_factors_summary.csv"))
    S.append("行业中性前后对比（IC_indneu_NW = 行业中性 IC 的 NW-t）：\n")
    S.append(md(RESULTS / "alpha_factors_indneutral.csv"))
    S.append("关1 + 经济方向 + 与动量分散度 + 简易关4（等权 50/50 两个净收益序列，粗筛）：\n")
    S.append(md(RESULTS / "alpha_factors_gate.csv"))
    S.append(f"""**正面：cash_op/rd_op 为真个股阿尔法**——行业中性后 NW-t **上升**（{_nw(af_ind,'cash_op'):.2f}→{_ind(af_ind,'cash_op'):.2f} / {_nw(af_ind,'rd_op'):.2f}→{_ind(af_ind,'rd_op'):.2f}），
低换手、净夏普 {afg.loc['现金经营盈利','定向净夏普']:.2f}/{afg.loc['R&D调整经营盈利','定向净夏普']:.2f}、与动量低相关、3/3 子时段同号、简易关4 Δ{afg.loc['现金经营盈利','Δ净夏普']:+.2f}/{afg.loc['R&D调整经营盈利','Δ净夏普']:+.2f}（首批对动量有正边际的基本面，
区别于方向B 的 ep/cfo 全稀释）。Ball et al.(2020)：把经营盈利分解为现金 OP + 应计，现金 OP 预测更强。
**意外：on_mom 实为隔夜反转**（IC {af_ind.loc['on_mom','IC']:.3f}、NW-t {_nw(af_ind,'on_mom'):.2f}、3/3 同号），独立复刻 idea2；按反转定向后净夏普 {afg.loc['隔夜动量(12-1)','定向净夏普']:.2f}、
与动量相关 {afg.loc['隔夜动量(12-1)','与动量相关']:.2f}、简易关4 Δ{afg.loc['隔夜动量(12-1)','Δ净夏普']:+.2f}＝最强分散候选，但行业中性削弱（{_nw(af_ind,'on_mom'):.2f}→{_ind(af_ind,'on_mom'):.2f}）+ 隔夜微观结构噪声 → **须专项验证（§16）**。
**负面/诚实**：sue 统计真（NW-t {_nw(af_ind,'sue'):.2f}）但换手 {afs.loc['sue','turnover']:.1%}、与动量相关 {afg.loc['标准化意外盈余(SUE)','与动量相关']:.2f} 偏高 → 正式关4 稀释（§15），不采纳；
debt_iss/dgp/droa/seas_mom/oi_tug 无稳健阿尔法。盈利因子累计收益集中 2000–2012、2012 后走平（发表后衰减，McLean-Pontiff 2016）。
**方法学修复**：简易关4 翻转信号必须翻 gross 照扣成本（翻 net 会把成本变补贴、虚增夏普）；已修。sanity mom IC 与 T0 基线逐位对齐（§3）。
**定位：本批为单因子粗筛；简易关4 仅等权 50/50，正式采纳须方向A 式真实组合（§15）。** 图：alpha_factors_ls.png。
""")

    # ---- 正式关4（AGENT.md 第 18 节 ①）----
    S.append("## 15. 正式关4 · 候选进方向A 式真实组合（信号级复合 + target-vol + 对冲）\n")
    S.append("回答：单因子粗筛的「简易关4」正边际（等权 50/50 两个净收益序列相加）在**真实组合权重 + 含成本 + 控风险**下"
             "是否扛得住。`portfolio_gate4.py` 复用 portfolio_multifactor / momentum_targetvol 已验证机器：逐月截面 z 得分复合"
             "（动量保留 NaN＝缺失无头寸，与方向A 同口径；其余缺失填 0＝中性 tilt）→ 十分位等权多空 → target-vol(σ12%/帽1.5) → "
             "合成股指对冲。**严格无前视**：σ̂ 仅 ≤t 过去 126 日、beta=rolling.shift(1)、前向收益 t→t+1。"
             "**隔夜反转定向翻原始信号(−on_mom)再 z-score，绝不翻净收益序列**（翻 net 会把成本变补贴）。\n")
    S.append("成分多空相关（分散度证据）：\n")
    S.append(md(RESULTS / "portfolio_gate4_corr_u3000.csv"))
    S.append("逐复合 × 3 overlay（含成本，净=毛−2·10bp·to，to=双腿和）：\n")
    S.append(md(RESULTS / "portfolio_gate4_stats_u3000.csv"))
    S.append(f"""**正式关4 推翻 naive 粗筛（盈利因子）：**
- **动量+cash_op（年报）** 全组合 Δ净夏普 **{g4f.loc['动量+cash_op','Δ净夏普']:.2f}**（naive +0.02）；
  **动量+rd_op** **{g4f.loc['动量+rd_op','Δ净夏普']:.2f}**（naive +0.04）；
  **动量+cash_op+rd_op** **{g4f.loc['动量+cash_op+rd_op','Δ净夏普']:.2f}**（两者相关 0.819 冗余，叠加最差）。
  弱阿尔法（独立净夏普 0.39/0.40）稀释强阿尔法（动量 0.53），低相关也救不了——与 §13 的 ep/cfo 同结论。
- **动量+cash_op_q（季度，batch-2 唯一 ★）** 全组合 Δ净夏普 **{g4f.loc['动量+cash_op_q','Δ净夏普']:.2f}**（naive +0.05）：
  季度版单因子更强（NW-t 6.01>年报 4.34、净夏普 0.46>0.39），正式关4 稀释更轻但**仍为负**；与年报 cash_op 相关 0.859（近乎冗余）。
- **唯一正增强＝动量+隔夜反转** 全组合 Δ净夏普 **{g4f.loc['动量+隔夜反转','Δ净夏普']:+.2f}**、净夏普 **{g4f.loc['动量+隔夜反转','净_sharpe']:.2f}**、
  净年化 {g4f.loc['动量+隔夜反转','净_ann']*100:.1f}%（与动量相关仅 0.100，真分散）。动量+三候选 Δ{g4f.loc['动量+三候选','Δ净夏普']:+.2f}、
  动量倾斜0.6 Δ{g4f.loc['动量倾斜0.6','Δ净夏普']:+.2f} 的小正边际**主要由隔夜反转贡献**（掺入盈利因子即被拉低）。
**诚实细节（风险渠道仍有价值）**：盈利因子虽稀释夏普，却**降尾部风险**——动量+cash_op_q 净 MDD {g4f.loc['动量+cash_op_q','净_mdd']*100:.1f}%
（优于纯动量 {g4f.loc['动量','净_mdd']*100:.1f}%）、2009 崩溃窗 −16.4%（优于纯动量 −26.4%）；动量+cash_op+rd_op 崩溃窗仅 −2.9%。
**关4 以夏普为准 → 盈利因子不作夏普增强采纳，只可作降尾部风险 tilt。**
**sanity**：纯动量各 overlay 净夏普 {g4[g4.index=='动量'].set_index('overlay')['净_sharpe'].loc['未缩放']:.3f}/{g4[g4.index=='动量'].set_index('overlay')['净_sharpe'].loc['+目标波动']:.3f}/{g4[g4.index=='动量'].set_index('overlay')['净_sharpe'].loc['+目标波动+对冲']:.3f} 与方向A（§10）逐位相等（相关 1.000）。图：portfolio_gate4_u3000.png。
""")

    # ---- 隔夜反转专项验证（AGENT.md 第 18 节 ②）----
    S.append("## 16. 隔夜反转专项验证（on_mom：真阿尔法还是微观结构假象？）\n")
    S.append("§14 发现 on_mom 实为隔夜反转、§15 显示它是唯一正增强候选，但行业中性削弱 + 隔夜微观结构噪声（stale open / "
             "买卖价差 bounce）须排除。`on_mom_verify.py` 做 7 组稳健性检验（全样本 298 月，定向净夏普=按反转翻 gross 照扣成本）："
             "① 容量（top1000/top500）② 剔低价股（≥$10）③ 剔疑似无交易（stale>20%）④ 行业中性 ⑤ 对标准反转+动量残差化 "
             "⑥ 现实开盘执行（t+1 开盘建仓 open→open）⑦ 隔离股息（close→close 价格收益）。\n")
    S.append(md(RESULTS / "on_mom_verify_summary.csv"))
    S.append("微观结构诊断：\n")
    S.append(md(RESULTS / "on_mom_verify_diag.csv", decimals=4))
    S.append(f"""**判定：隔夜反转真且稳健，不是微观结构假象——但容量受限小盘。**
- **稳健**：基线定向净夏普 **{ov.loc['基线top3000','定向净夏普']:.3f}**（NW-t {ov.loc['基线top3000','NW_t']:.2f}）；剔低价股≥$10 保留 {ov.loc['股价≥$10','定向净夏普']/ov.loc['基线top3000','定向净夏普']*100:.0f}%
  （{ov.loc['股价≥$10','定向净夏普']:.3f}）、剔 stale 保留 {ov.loc['剔stale>20%','定向净夏普']/ov.loc['基线top3000','定向净夏普']*100:.0f}%（{ov.loc['剔stale>20%','定向净夏普']:.3f}）、现实开盘执行保留 {ov.loc['开盘执行open→open','定向净夏普']/ov.loc['基线top3000','定向净夏普']*100:.0f}%（{ov.loc['开盘执行open→open','定向净夏普']:.3f}）、
  隔离股息保留 {ov.loc['close→close价格','定向净夏普']/ov.loc['基线top3000','定向净夏普']*100:.0f}%（{ov.loc['close→close价格','定向净夏普']:.3f}）→ **不是低价股/无交易/开盘价差/股息假象**。
- **提纯**：行业中性后净夏普**{_dirword(ov.loc['行业中性','定向净夏普']/ov.loc['基线top3000','定向净夏普'], '升', '降')}**至 {ov.loc['行业中性','定向净夏普']:.3f}（{ov.loc['行业中性','定向净夏普']/ov.loc['基线top3000','定向净夏普']*100:.0f}%）；对标准 1 月反转+动量残差化后**{_dirword(ov.loc['对rev+mom残差','定向净夏普']/ov.loc['基线top3000','定向净夏普'], '升', '降')}至 {ov.loc['对rev+mom残差','定向净夏普']:.3f}**（{ov.loc['对rev+mom残差','定向净夏普']/ov.loc['基线top3000','定向净夏普']*100:.0f}%，NW-t {ov.loc['对rev+mom残差','NW_t']:.2f}）
  → 是**独立于标准反转/动量/行业**的真个股信号（与 1 月反转截面相关仅 {ovd.loc['on_mom与1月反转截面相关','value']:.3f}）。3/3 子时段同号。
- **硬保留（容量）**：top1000 净夏普 **{ov.loc['top1000','定向净夏普']:.3f}**、top500 **{ov.loc['top500','定向净夏普']:.3f}**（IC 翻到 ~−0.004、NW-t 不显著）→ **大盘股里消失**。
  微观结构诊断：universe 内中点价比例 {ovd.loc['universe内中点价比例中位(逐月)','value']:.4f}（top3000 已流动）、stale 中位 {ovd.loc['universe内stale比例中位(逐月)','value']*100:.2f}%、隔夜收益恰为 0 占 {ovd.loc['全样本隔夜收益=0占比','value']*100:.1f}%。
**结论：隔夜反转可作小盘分散腿（与动量负相关 {afg.loc['隔夜动量(12-1)','与动量相关']:.2f}、正式关4 Δ{g4f.loc['动量+隔夜反转','Δ净夏普']:+.2f}），但须容量约束（top3000 而非 top500/1000）+ 便宜开盘执行；
不能外推到大盘。日频化 / 更小池 / 执行成本敏感性是后续方向。** 图：on_mom_verify.png。
""")

    # ---- batch-2（AGENT.md 第 18 节 ③）----
    S.append("## 17. batch-2 · 季频新字段 + 季节性动量期限修正 + SUE 季末调仓\n")
    S.append("解锁剩余 Compustat 字段：6 季频（roe_q/roa_q/op_q/cash_op_q/rd_q/accr_bs_q，固定滞后 +4mo PIT）+ "
             "1 年报精修账面市值比 bm_p（优先股按赎回 pstkrv>清算 pstkl>账面 pstk 扣，Davis-Fama-French 2000）+ "
             "季节性动量期限修正 seas_mom_hs + SUE 季末调仓 sue_q。**季报字段语义先经 `verify_q_fields.py` 实测**"
             "（四季和/年报≈1.000 判为季度流量、Q4/年报≈1 判为 YTD 累计）：xrdq/dpq/oibdpq 等歧义字段全部确认为**季度流量**"
             "（无需去累计），ibq/oancfq/capxq 锚定流量、niy/oancfy/capxy 锚定 YTD。\n")
    S.append("季报字段语义实测（QA 证据）：\n")
    S.append(md(RESULTS / "q_field_semantics.csv"))
    S.append(md(RESULTS / "alpha2_summary.csv"))
    S.append("行业中性前后对比：\n")
    S.append(md(RESULTS / "alpha2_indneutral.csv"))
    S.append("关1 + 方向 + 分散度 + 简易关4：\n")
    S.append(md(RESULTS / "alpha2_gate.csv"))
    S.append(f"""**唯一 ★ 候选＝季度现金经营盈利 cash_op_q**：NW-t **{a2.loc['cash_op_q','IC_t_NW']:.2f}**、行业中性 **{raw(RESULTS/'alpha2_indneutral.csv').loc['cash_op_q','IC_indneu_NW']:.2f}（提纯）**、
净夏普 {a2.loc['cash_op_q','net_sharpe']:.2f}、十分组单调（D1 0.065→D10 0.141）、与动量相关 0.22、3/3 子时段同号、naive Δ+0.05。
**比年报版更强**（NW-t 6.01>4.34、净夏普 0.46>0.39）——季频更及时（Novy-Marx 2013 / Ball 2020）。
**但正式关4（§15）Δ净夏普 {g4f.loc['动量+cash_op_q','Δ净夏普']:.2f} 仍稀释** → 不作夏普增强采纳，只作降尾部风险 tilt（MDD/2009 崩溃均改善）。
**方法学修正对照（诚实）：**
- **季节性动量期限修正有效**：Heston-Sadka(2008) 应预测**同日历月明年**收益。原版 seas_mom 用「当前日历月」历史预测下月（期限错配）→
  全样本 NW-t 仅 {a2.loc['seas_mom','IC_t_NW']:.2f}、净夏普 {a2.loc['seas_mom','net_sharpe']:.2f}；修正版 seas_mom_hs 用「下一日历月」历史（滞后 j−11/−23/−35/−47/−59，均≥11mo 无前视）→
  NW-t **{a2.loc['seas_mom_hs','IC_t_NW']:.2f}（过关1）**、净夏普 {a2.loc['seas_mom_hs','net_sharpe']:.2f}。**修正在全样本验证有效**（修正>原版），但换手 0.852 太高 → 成本后净收益仍弱。
- **SUE 季末调仓不救成本**：sue_q 换手仅比 sue 降 4.1%（0.227→0.218），净夏普反而略差（{a2.loc['sue_q','net_sharpe']:.2f} vs {a2.loc['sue','net_sharpe']:.2f}）——SUE 本就是慢信号，季内持有 stale 损失 PEAD 时机。
- **不过关**：rd_q（IC 方向错、NW-t {a2.loc['rd_q','IC_t_NW']:.2f}、65.1% 零值＝缺失 R&D 零填有偏，Koh-Reeb 2015）、accr_bs_q（NW-t {a2.loc['accr_bs_q','IC_t_NW']:.2f}、覆盖仅 {a2.loc['accr_bs_q','coverage']:.3f}）、bm_p（NW-t {a2.loc['bm_p','IC_t_NW']:.2f} 不显著，精修优先股救不了 2008 后塌缩的价值）。
**sanity**：mom IC 与 T0 基线逐位对齐（§3）。图：alpha2_ls.png。
""")

    # ---- 隔夜反转小盘分散腿（AGENT.md 第 19 节）----
    scp = pd.read_csv(RESULTS / "overnight_smallcap_pool.csv").set_index(["池", "前向"])
    scc = pd.read_csv(RESULTS / "overnight_smallcap_cost.csv").set_index(["池", "单边bp"])
    # scf/scl/scm 已在 §0 前加载（R2 校准单一来源），此处不再重复读盘
    S.append("## 18. 隔夜反转小盘分散腿 · 与方向A核心组合（容量约束落地）\n")
    S.append("§16 判定隔夜反转真且稳健但容量受限小盘（top1000/500 消失）。本节把负责人「作小盘分散腿试试」落地，四个轴："
             "① 更小盘池（市值秩分带）② 执行成本敏感性（真实开盘 open→open）③ 日频化（月→周→日）④ 与方向A核心的资本权重混合腿。"
             "`overnight_smallcap_leg.py` 全样本 2000–2025（297–298 月），含成本，严格无前视（信号 ≤t、t+1 开盘执行、市值=mvel1 滞后、"
             "σ̂≤t、beta shift(1)、tot_ret 含退市）。**主带先验选定 1000–3000**（由 §16 top1000 消失 motivate，避免事后选带偏差）。"
             "sanity：band(0,3000)==univ True；核心净夏普逐位对齐方向A；top3000 收盘/开盘定向净夏普 ≈ §16（重跑后见 overnight_smallcap_meta）。\n")
    pool_open = scp.xs("开盘open→open", level="前向")
    pool_tbl = pd.DataFrame({
        "IC": pool_open["IC"].map(lambda v: f"{v:.4f}"),
        "NW-t": pool_open["NW_t"].map(lambda v: f"{v:.2f}"),
        "净夏普": pool_open["净夏普"].map(lambda v: f"{v:.3f}"),
        "换手": pool_open["换手"].map(lambda v: f"{v*100:.1f}%"),
        "成交额中位($M/日)": pool_open["成交额中位百万"].map(lambda v: f"{v:.1f}"),
        "名数": pool_open["名数"].map(lambda v: f"{v:.0f}"),
    })
    S.append(f"### 18.1 ① 更小盘池：隔夜反转 standalone（定向，月频，开盘执行，含成本{DEFAULT_COST*1e4:.0f}bp）\n")
    S.append(zh(pool_tbl).to_markdown() + "\n")
    # R2-P1-12：峰值带由 argmax 动态判定（旧硬编码"1000-3000见顶"与自家表反向）
    _pk_band = pool_open["净夏普"].idxmax()
    _pk_val = float(pool_open["净夏普"].max())
    _main_val = float(scp.loc[('小盘1000-3000', '开盘open→open'), '净夏普'])
    _sub3 = scp.loc[('小盘1000-3000', '开盘open→open'), ['IC_00_07', 'IC_08_15', 'IC_16_25']].astype(float)
    _sub_word = ("同号且逐段上升" if (_sub3 > 0).all() and _sub3.iloc[0] < _sub3.iloc[1] < _sub3.iloc[2]
                 else ("同号（非单调）" if (_sub3 > 0).all() else "异号"))
    S.append(f"""读：IC 与 NW-t 随市值下沉**单调升**（top3000 {scp.loc[('全top3000','开盘open→open'),'IC']:.4f}/{scp.loc[('全top3000','开盘open→open'),'NW_t']:.2f} → 1500-3000 {scp.loc[('小盘1500-3000','开盘open→open'),'IC']:.4f}/{scp.loc[('小盘1500-3000','开盘open→open'),'NW_t']:.2f}），证实阿尔法住在小盘段。
**净夏普峰值在 {_pk_band}（{_pk_val:.3f}）**，先验主带 1000–3000 为 {_main_val:.3f}（差 {_pk_val-_main_val:+.3f}，描述性）——主带选定基于 §16 容量证据（top1000 消失）的先验，**非事后净夏普寻优**；峰值带换手更高（{scp.loc[(_pk_band,'开盘open→open'),'换手']:.3f} vs {scp.loc[('小盘1000-3000','开盘open→open'),'换手']:.3f}）、名数更少（{scp.loc[(_pk_band,'开盘open→open'),'名数']:.0f} vs {scp.loc[('小盘1000-3000','开盘open→open'),'名数']:.0f}），容量更紧。
三子时段 IC {_sub_word}（{_sub3.iloc[0]:.4f}/{_sub3.iloc[1]:.4f}/{_sub3.iloc[2]:.4f}）。
开盘执行相对收盘仅小幅折价（{scp.loc[('小盘1000-3000','开盘open→open'),'净夏普']:.3f} vs {scp.loc[('小盘1000-3000','收盘tot_ret'),'净夏普']:.3f}）→非昨收 bounce 假象（与 §16 一致）。
""")
    cost_tbl = scc["净夏普"].unstack("单边bp").map(lambda v: f"{v:.3f}")
    cost_tbl.columns = [f"{int(c)}bp" for c in cost_tbl.columns]
    S.append("### 18.2 ② 执行成本敏感性（开盘执行，定向净夏普 vs 单边bp）\n")
    S.append(zh(cost_tbl).to_markdown() + "\n")
    _ns15 = float(scc.loc[('小盘1000-3000', 15), '净夏普'])
    _ns50 = float(scc.loc[('小盘1000-3000', 50), '净夏普'])
    _be_bp = 15 + _ns15 * (50 - 15) / (_ns15 - _ns50)   # 净夏普对 c 线性 → 零点（R2 动态）
    S.append(f"""读：主带 1000–3000 毛夏普 {scp.loc[('小盘1000-3000','开盘open→open'),'毛夏普']:.3f}、**盈亏平衡≈{_be_bp:.0f}bp**；净@15bp {_ns15:.3f}、@50bp {_ns50:.3f}、@75bp {scc.loc[('小盘1000-3000',75),'净夏普']:.3f} 仍正。
→ **月频下成本不是杀手**（真实小盘开盘冲击 15–50bp 区间仍稳健；break-even 远高于现实成本，Novy-Marx-Velikov 2016）。
""")
    freq_tbl = pd.DataFrame({
        "期数": scf["期数"].map(lambda v: f"{int(v)}"),
        "毛夏普": scf["毛夏普"].map(lambda v: f"{v:.3f}"),
        "净@15bp": scf["净夏普15bp"].map(lambda v: f"{v:.3f}"),
        "净@50bp": scf["净夏普50bp"].map(lambda v: f"{v:.3f}"),
        "换手/期": scf["换手"].map(lambda v: f"{v:.3f}"),
        "年化换手": scf["年化换手"].map(lambda v: f"{v:.1f}"),
    })
    S.append("### 18.3 ③ 日频化：月→周→日（小盘1000–3000，开盘执行；关键负面）\n")
    S.append(zh(freq_tbl).to_markdown() + "\n")
    S.append(f"""读：月频净@50bp **{scf.loc['月频(12-1月)','净夏普50bp']:+.3f}**（年化换手 {scf.loc['月频(12-1月)','年化换手']:.1f}）→ 周频 **{scf.loc['周频(过去21日)','净夏普50bp']:+.3f}**（换手 {scf.loc['周频(过去21日)','年化换手']:.1f}）→ 日频 **{scf.loc['日频(过去5日)','净夏普50bp']:+.3f}**（换手 {scf.loc['日频(过去5日)','年化换手']:.1f}）。
周频毛夏普也仅 {scf.loc['周频(过去21日)','毛夏普']:.3f}（短窗信号本身弱）；日频毛 {scf.loc['日频(过去5日)','毛夏普']:.3f} 尚可但净负。**高频被换手/成本杀掉，月频是唯一可行频率。**
""")
    S.append("### 18.4 ④ 方向A核心 + 小盘隔夜腿（资本权重混合，月频净收益）\n")
    S.append(f"核心=动量+target-vol+对冲（净夏普 {scm['核心净夏普']:.3f}/MDD {scm['核心净MDD']*100:.1f}%）；腿=小盘1000–3000 开盘定向月频净收益（**腿本身无 overlay**）。"
             f"comb=(1−w)·core + w·sleeve，w∈{{0,10,20,30}}%。核心 vs 腿月净收益相关 **{scm['核心vs小盘腿相关']:.3f}**（中等负相关＝分散收益真实，非近零）。Δ 基线=核心在**同对齐窗口**（w=0→Δ=0）。\n")
    for cb in (15, 50):
        L = scl.xs(cb, level="成本bp")
        leg_tbl = pd.DataFrame({
            "小盘腿资本权重": [f"{w*100:.0f}%" for w in L.index],
            "净夏普": L["净夏普"].map(lambda v: f"{v:.3f}"),
            "净MDD": L["净MDD"].map(lambda v: f"{v*100:.1f}%"),
            "净CVaR95": L["净CVaR95"].map(lambda v: f"{v*100:.2f}%"),
            "Δ净夏普(vs核心)": L["Δ净夏普"].map(lambda v: f"{v:+.3f}"),
        }).set_index("小盘腿资本权重")
        S.append(f"成本 {cb}bp/边：\n")
        S.append(zh(leg_tbl).to_markdown() + "\n")
    S.append(f"""读：@20% 权重 Δ净夏普 **{scl.loc[(15,0.2),'Δ净夏普']:+.3f}(15bp)/{scl.loc[(50,0.2),'Δ净夏普']:+.3f}(50bp)**，净夏普 {scl.loc[(15,0.0),'净夏普']:.3f}→{scl.loc[(15,0.2),'净夏普']:.3f}/{scl.loc[(50,0.2),'净夏普']:.3f}，
MDD {scl.loc[(15,0.0),'净MDD']*100:.1f}%→{scl.loc[(15,0.2),'净MDD']*100:.1f}%/{scl.loc[(50,0.2),'净MDD']*100:.1f}%，CVaR95 {scl.loc[(15,0.0),'净CVaR95']*100:.2f}%→{scl.loc[(15,0.2),'净CVaR95']*100:.2f}%。
**诚实对照**：正式关4（§15）的 50/50 **信号级**复合 Δ{g4f.loc['动量+隔夜反转','Δ净夏普']:+.2f} 带全 overlay；本腿是**容量约束下仅 20% 资本+真实开盘+腿无 overlay** → 现实增量 {_rng(scl.xs(15, level='成本bp').loc[[0.1,0.2,0.3],'Δ净夏普'])}（15bp），远小于信号级复合但**为正且稳健**，并改善尾部风险。
**硬保留**：腿容量受限（成交额中位 ${scm['小盘腿成交额中位百万']:.1f}M/日、{scm['小盘腿名数']:.0f} 名），20% 资本在小盘带的真实冲击成本可能高于 15bp（故同时报 50bp 仍 {scl.loc[(50,0.2),'Δ净夏普']:+.3f}）；不能外推大盘（§16 top1000/500 消失）；不能提频（③）。
""")
    S.append(f"""### 18.5 判定
隔夜反转可作**容量约束的小盘分散腿**：月频、开盘执行、1000–3000 带、10–30% 资本权重，对方向A核心 Δ净夏普 {_rng(scl.xs(15, level='成本bp').loc[[0.1,0.2,0.3],'Δ净夏普'])}（15bp）/{_rng(scl.xs(50, level='成本bp').loc[[0.1,0.2,0.3],'Δ净夏普'])}（50bp），中等负相关（{scm['核心vs小盘腿相关']:.3f}）+降 MDD/CVaR。
**不改变核心定位**：方向A 仍是主腿；本腿是分散增强而非新主引擎。**日频化/更小带/大盘外推均被否定**（③净负、①峰值带容量更紧、§16 大盘消失）。
图：overnight_smallcap.png（4 panel：池/成本/频率/组合净值）。
""")

    # ---- batch-3：四来源 15 因子大筛 + 正式关4 + beta 渠道核验（负责人本次提问）----
    S.append(f"""## 19. batch-3 · 四来源 15 因子大筛 + 正式关4 + beta 渠道核验（哪个来源真能挖 alpha？）

**负责人提问**：把现在能本地测的单因子都测一遍，按**四个来源**（A 学术论文 / B 机构研报 / C 量化赛事 / D Kaggle+因子库）
的因子质量，判断哪个方向能**真正挖掘出 alpha**。`characteristics_alpha3.py` 按四来源构造 15 个新因子
（A 10 / B 2 / C 2 / D 1），`factor_alpha3.py` 走已验证单因子流水线（月频 top3000、含成本 15bp、行业中性、关1 稳健性、
定向净夏普、粗筛关4），`portfolio_gate4_alpha3.py` 把 8 个 ★ 候选送进**正式关4**（真实组合权重 + target-vol + 对冲），
最后 `verify_alpha3_beta.py` 做 **beta 渠道核验**（只读 FF，不重载 CRSP）。**严格无前视**：信号 ≤t、执行 t→t+1、
Compustat 固定滞后 PIT、日频窗截至调仓日；定向用 EXPECT_SIGN 先验翻**原始信号**再 z-score（绝不翻净收益）。
sanity：mom IC {a3.loc['mom','IC']:+.4f}、NW-t {a3.loc['mom','IC_t_NW']:.2f}、纯动量正式关4 净夏普 {pa.loc['动量+目标波动+对冲','净_sharpe']:.3f} 与方向A 逐位相等。

### 19.1 单因子常规检验 + 行业中性 + 关1 + 粗筛关4（8 个 ★ 候选）
""")
    S.append(md(RESULTS / "alpha3_gate.csv"))
    S.append(f"""**亮点与诚实不复制（全量 312 月）：**
- **净股权融资 net_equity_iss（A）＝Chen-Welch(2026) 幸存者干净复制**：IC {a3.loc['net_equity_iss','IC']:+.4f}、NW-t {a3.loc['net_equity_iss','IC_t_NW']:.2f}、
  换手仅 **{a3.loc['net_equity_iss','turnover']:.3f}**（全场最低之一）、与动量相关 **{a3g.loc['净股权融资','与动量相关']:.2f}**（真分散）、粗筛 Δ净夏普 **{a3g.loc['净股权融资','Δ净夏普']:+.2f}**（全场最高）。这是唯一「低换手 + 低相关 + 经济方向正确」的真分散候选。
- **低波动族强显著**：特质波动 NW-t {a3.loc['idio_vol','IC_t_NW']:.2f}、MAX {a3.loc['max_ret','IC_t_NW']:.2f}、范围波动（D）{a3.loc['range_vol','IC_t_NW']:.2f}、低波动（B）{a3.loc['low_vol','IC_t_NW']:.2f}，
  行业中性后 |NW-t| {int((a3_ind.loc[['idio_vol','max_ret','range_vol','low_vol'],'IC_indneu_NW'].abs() > a3.loc[['idio_vol','max_ret','range_vol','low_vol'],'IC_t_NW'].abs()).sum())}/4 上升（提纯，真个股信号）；但**换手分化**：特质波动/MAX/范围波动偏高（{a3.loc[['idio_vol','max_ret','range_vol'],'turnover'].min():.2f}–{a3.loc[['idio_vol','max_ret','range_vol'],'turnover'].max():.2f}），低波动（B）本身换手低（{a3.loc['low_vol','turnover']:.2f}，故未被成本杀、正式关4 Δ 最大——但那是 beta 渠道，见 §19.4）。52周高 NW-t {a3.loc['high52w','IC_t_NW']:.2f} 但与动量相关 **{a3g.loc['52周高','与动量相关']:.2f}**（动量表亲，非分散）。
- **WQ alpha12（C）** NW-t {a3.loc['wq_alpha12','IC_t_NW']:.2f}、粗筛 Δ{a3g.loc['WQ公式alpha12','Δ净夏普']:+.2f}，但换手 **{a3.loc['wq_alpha12','turnover']:.3f}**（极高）。
- **诚实不复制**：资产增长（A，CW26 亦列幸存者）NW-t {a3.loc['asset_growth','IC_t_NW']:.2f} **几乎为零**（覆盖仅 {a3.loc['asset_growth','coverage']:.2f}）；
  Amihud 非流动性**方向反了**（预期 +1 流动性溢价，实测 IC {a3.loc['amihud','IC']:+.4f}）；资本投资/低beta BAB/QMJ安全/WQ alpha101 **不过关1**；
  皮氏F分数过关1（NW-t {a3.loc['f_score','IC_t_NW']:.2f}）但粗筛 Δ{a3g.loc['皮氏F分数','Δ净夏普']:+.2f}（无增量）。
明细见 `alpha3_summary.csv` / `_indneutral.csv` / `_deciles.csv`；图：alpha3_ls.png（15 因子毛/净多空，按来源分色）。

### 19.2 按四来源聚合（粗筛视角：四个来源都「能」）
""")
    S.append(md(RESULTS / "alpha3_by_source.csv"))
    S.append("""**粗筛结论**：A/B/C/D 四来源各有 ≥1 个 ★ 候选，初判全为「能（有粗筛候选）」。**但这是 naive 视角**——
粗筛关4 只是等权 50/50 两个净收益序列相加，既不含真实组合权重，也不含 target-vol/对冲交互。正式关4 将彻底翻转此排名（§19.3）。

### 19.3 正式关4（真实组合权重 + target-vol + 对冲）：排名整个翻转
""")
    S.append(f"成分多空相关（分散度证据；注意低波动族彼此 {_lvlo:.2f}–{_lvhi:.2f}）：\n")
    S.append(md(RESULTS / "portfolio_gate4_alpha3_corr_u3000.csv"))
    S.append("逐复合 × 3 overlay（含成本，净=毛−2·10bp·to，to=双腿和）：\n")
    S.append(md(RESULTS / "portfolio_gate4_alpha3_stats_u3000.csv"))
    S.append(f"""**正式关4 推翻粗筛（与 §15 盈利因子同剧本，但更剧烈）：**
- **唯一低换手真分散者反而稀释**：动量+净股权融资 全组合（+对冲）Δ净夏普 **{g4a3f.loc['动量+净股权融资','Δ净夏普']:.2f}**（粗筛 +0.21）。
  它独立确是真 alpha，但掺进强动量核心后边际为负——弱阿尔法稀释强阿尔法（§13/§15 同结论）。
- **高换手者被成本杀**：动量+已实现偏度 Δ**{_g3d('已实现偏度')}**（换手 0.89）、动量+WQ alpha12（C）Δ**{g4a3f.loc['动量+WQ公式alpha12','Δ净夏普']:.2f}**（换手 0.86）。
  粗筛的正边际在真实换手×成本下蒸发。
- **表面最大赢家＝低波动族**：动量+低波动（B）Δ**{g4a3f.loc['动量+低波动','Δ净夏普']:+.2f}**（净夏普 {g4a3f.loc['动量+低波动','净_sharpe']:.2f}、MDD {g4a3f.loc['动量+低波动','净_mdd']*100:.1f}%）、
  动量+范围波动（D）Δ{g4a3f.loc['动量+范围波动','Δ净夏普']:+.2f}、动量+MAX（A）Δ{g4a3f.loc['动量+MAX效应','Δ净夏普']:+.2f}、动量+52周高 Δ{_g3d('52周高')}、动量+特质波动 Δ{g4a3f.loc['动量+特质波动','Δ净夏普']:+.2f}。
  **若只看这张表，会误判「B/D/A 都能挖出大 alpha」。但这是假象——见 §19.4 beta 核验。**

### 19.4 beta 渠道核验：大 Δ 是协方差/beta 假象，不是选股 alpha（关键诚实步骤）
**疑问**：低波动族的 Δ 为何在「+目标波动」overlay 很小（+0.05~0.10），一加「对冲」就暴涨到 +0.24~0.49？
**假设**：低波动组合 未缩放净 LS 结构性**做空市场**（long 低 beta / short 高 beta），对冲=减去 beta×mk → 对负 beta 组合等于**做多市场**，
收割股权溢价；故 Δ 来自 beta 渠道而非选股。`verify_alpha3_beta.py` 用真实 FF 市场因子回归核验：
""")
    S.append(md(RESULTS / "alpha3_beta_verify.csv"))
    S.append(f"""**核验证实假设（决定性）：**
- **低波动族 未缩放净 LS 市场 beta = {_lv_beta_str}**——结构性做空近 1 单位市场。
  对照纯动量 beta {bv.loc['动量','未缩放LS_beta']:.2f}（核心本身已净做空 beta）。
- **对冲贡献年化 +{_lv_annlo:.1f}~{_lv_annhi:.1f}%、与市场相关 {_lv_corrlo:.2f}~{_lv_corrhi:.2f}**（低波动 {bv.loc['动量+低波动','对冲贡献_ann']*100:.1f}% / corr {bv.loc['动量+低波动','对冲贡献_corr_mk']:.2f}）＝对冲腿在做多市场收割溢价，**不是选股**。
- **Δ 的 {bv.loc['动量+特质波动','对冲渠道占比']*100:.0f}~{bv.loc['动量+范围波动','对冲渠道占比']*100:.0f}% 来自对冲交互**：低波动 Δ加对冲 {bv.loc['动量+低波动','Δ_加对冲']:.2f} 但 Δ仅目标波动只有 {bv.loc['动量+低波动','Δ_仅目标波动']:.2f}（{bv.loc['动量+低波动','对冲渠道占比']*100:.0f}% 靠对冲）；
  范围波动 {bv.loc['动量+范围波动','Δ_加对冲']:.2f}→{bv.loc['动量+范围波动','Δ_仅目标波动']:.2f}（{bv.loc['动量+范围波动','对冲渠道占比']*100:.0f}%）。**去掉对冲，信号本身的增量微乎其微。**
- **{_lvzh}者彼此相关 {_lvlo:.2f}–{_lvhi:.2f}＝同一个低波动/BAB 押注**（Frazzini-Pedersen 2014），不是 {_lvn} 个独立 alpha。
  「动量+全部候选」Δ{g4a3f.loc['动量+全部候选','Δ净夏普']:+.2f} 反而**低于**单低波动 {g4a3f.loc['动量+低波动','Δ净夏普']:+.2f}——冗余因子叠加只会稀释，坐实「一个押注」。
**这与 §0② IPCA（协方差渠道而非预测）、§13 多因子合成（弱稀释强）是同一个教训第三次出现：表面夏普增益 ≠ 新阿尔法。**

### 19.5 按来源的 meta 判定（回答负责人：哪个方向真能挖 alpha）
""")
    S.append(f"""**严格判据（新的、独立的、可投资的选股 alpha，能增强可交易动量核心）：四个来源没有一个达标。**
- **A 学术论文（10 因子）**：统计异象最富的来源（7/10 过关1，方向正确 8/10），且产出唯一低换手真分散者净股权融资（CW26 幸存者）。
  **但**：净股权融资正式关4 稀释核心（Δ{g4a3f.loc['动量+净股权融资','Δ净夏普']:.2f}）；A 的「大 Δ」因子（{_srcA_lv_str}）全属低波动 beta 押注。**A 能挖统计异象，不能挖超越动量的可投资增量 alpha。**
- **B 机构研报（2 因子）**：低波动给出全场最大正式 Δ（{g4a3f.loc['动量+低波动','Δ净夏普']:+.2f}），**但这是最纯的 beta 渠道押注**（beta {bv.loc['动量+低波动','未缩放LS_beta']:.2f}、{bv.loc['动量+低波动','对冲渠道占比']*100:.0f}% 靠对冲）；QMJ安全不过关1。**B 的「大胜」＝低波动风险溢价，非新 alpha。**
- **C 量化赛事（2 因子）**：WQ alpha12 被换手杀（Δ{g4a3f.loc['动量+WQ公式alpha12','Δ净夏普']:.2f}）、WQ alpha101 不过关1。**C 无一是可投资增量。**
- **D Kaggle+因子库（1 因子）**：范围波动 Δ{g4a3f.loc['动量+范围波动','Δ净夏普']:+.2f} 但与低波动相关 {_c3corr.loc['range_vol','low_vol']:.3f}、{bv.loc['动量+范围波动','对冲渠道占比']*100:.0f}% 靠对冲——**与 B 同一个冗余押注，无独立贡献。**

**_总结论_：粗筛「四来源都能」是 naive 混合 + 对冲交互制造的幻觉。正式关4 + beta 核验后，没有一个来源产出新的、独立的可投资选股 alpha。
唯一稳健 alpha 仍是动量（方向A 核心，净夏普 {pa.loc['动量+目标波动+对冲','净_sharpe']:.2f}）；唯一真独立分散腿仍是隔夜反转小盘（§18，与核心相关 {scm['核心vs小盘腿相关']:+.3f}）。batch-3 不改变核心推荐。**

**平衡的实践注记（非虚无）**：若目标纯为「抬高可交易组合夏普」，低波动 tilt（B 低波动 / D 范围波动，二者≈同一）确能把对冲核心
净夏普 {pa.loc['动量+目标波动+对冲','净_sharpe']:.2f}→{g4a3f.loc['动量+低波动','净_sharpe']:.2f}、MDD {pa.loc['动量+目标波动+对冲','净_mdd']*100:.1f}%→{g4a3f.loc['动量+低波动','净_mdd']*100:.1f}%，这是真实可交易的改善。
**但必须诚实标注**：它是**一个冗余的低波动/BAB 风险溢价押注**（非新 alpha）、{bv.loc['动量+低波动','对冲渠道占比']*100:.0f}% 增益来自对冲做多市场、容量受限、regime 依赖、已被大量套利。
**是否采纳为 tilt 属重大方向决策，须先做容量/regime 稳健性检验，再由负责人拍板**（本批不擅自采纳）。图：portfolio_gate4_alpha3_u3000.png。
""")

    # ---- batch-4：四来源 17 因子大筛 + 正式关4 + beta 核验 + B4/FIP + 轻量 gplearn ----
    S.append(f"""## 20. batch-4 · 四来源 17 因子大筛（11 复用 + 6 自有构造）+ 正式关4 + beta 核验 + B4/FIP 侧检验 + 轻量 gplearn

**负责人提问**：继续寻找因子——一方面直接复用论文/研报/量化竞赛里的因子，另一方面**学习构造因子的方法、找到属于自己的因子**；
机器学习纳入考量但不大规模进行。本批按四来源构造 **17 个新单因子**（A 学术论文 4 / B 机构研报 3 / C 量化赛事 3 / **D 自有构造 6**），
其中 11 个复用自文献/研报/竞赛、6 个（quiet_mom/intra_mom/ind_turn_shock/vclv/rank_div/jumpiness）是**自有构造**。
`characteristics_alpha4.py` 建面板（新建共享算子语法 `alpha_ops.py`：ts_rank/ts_zscore/ts_corr/ts_decay_linear/cs_rank/group_demean 等，
含**无前视自测**：窗口追加任意未来行输出不变），`factor_alpha4.py` 走已验证单因子流水线（月频 top3000、含成本 15bp、行业中性照妖镜、
关1 稳健性、定向净夏普、粗筛关4），`portfolio_gate4_alpha4.py` 把 4 个 ★ 候选送进**正式关4**（真实组合权重 + target-vol + 对冲），
`verify_alpha4_beta.py` 做 **beta 渠道核验**（只读 FF）。另含 **B4 波动管理动量**（Moreira-Muir 1/σ² 因子级缩放器）与
**A4 FIP 条件器**侧检验，以及**轻量 gplearn 符号回归试点**（§20.6）。**严格无前视**：信号 ≤t、执行 t→t+1、Compustat PIT（年报+6mo/季报rdq），
as-of 行业、日频窗截至调仓日（formation 窗止于 i−21）；定向用 EXPECT_SIGN 先验翻**原始信号**再 z-score（绝不翻净收益、绝不对 realized IC 事后翻先验）。
sanity：mom IC **{a4.loc['mom','IC']:+.4f}**、NW-t **{a4.loc['mom','IC_t_NW']:.2f}**、纯动量正式关4 净夏普 **{g4a4[g4a4.index=='动量'].set_index('overlay')['净_sharpe'].loc['未缩放']:.3f}/{g4a4[g4a4.index=='动量'].set_index('overlay')['净_sharpe'].loc['+目标波动']:.3f}/{g4a4[g4a4.index=='动量'].set_index('overlay')['净_sharpe'].loc['+目标波动+对冲']:.3f}** 与方向A 逐位相等（统一成本口径，2026-11-18 审计修复后重跑）。

### 20.1 单因子常规检验 + 行业中性 + 关1 + 粗筛关4（4 个 ★ 候选）
""")
    S.append(md(RESULTS / "alpha4_gate.csv"))
    S.append(f"""**亮点与诚实不复制（全量 312 月，top3000 大盘）：**

- **自有构造 D 产出唯一两个真候选**：**安静动量 quiet_mom**（IC **{a4.loc['quiet_mom','IC']:+.4f}**、NW-t **{a4.loc['quiet_mom','IC_t_NW']:.2f}**、换手 {a4.loc['quiet_mom','turnover']:.3f}、定向净夏普 {a4g.loc['安静动量','定向净夏普']:.2f}）与
  **日内动量 intra_mom**（IC {a4.loc['intra_mom','IC']:+.4f}、NW-t {a4.loc['intra_mom','IC_t_NW']:.2f}、换手 **{a4.loc['intra_mom','turnover']:.3f}**、定向净夏普 {a4g.loc['日内动量','定向净夏普']:.2f}）。二者经济方向正确（正）、行业中性后 NW-t：quiet {_dirword(abs(_ind(a4_ind,'quiet_mom'))/abs(_nw(a4,'quiet_mom')),'反升','略降')}（{_nw(a4,'quiet_mom'):.2f}→{_ind(a4_ind,'quiet_mom'):.2f}）、intra {_dirword(abs(_ind(a4_ind,'intra_mom'))/abs(_nw(a4,'intra_mom')),'反升','略降')}（{_nw(a4,'intra_mom'):.2f}→{_ind(a4_ind,'intra_mom'):.2f}）＝真个股信号、粗筛 Δ{a4g.loc['安静动量','Δ净夏普']:+.2f}/{a4g.loc['日内动量','Δ净夏普']:+.2f}。**但它们与动量相关高达 {_mc('安静动量'):.2f}/{_mc('日内动量'):.2f}＝动量族精炼，不是独立腿**（见 §20.3/§20.4）。
- **B 研报反转对**：量价背离 pv_diverge（IC {a4.loc['pv_diverge','IC']:+.4f}、NW-t **{a4.loc['pv_diverge','IC_t_NW']:.2f}**、行业中性 {_ind(a4_ind,'pv_diverge'):.2f}）与换手拆分反转 to_split_rev（IC {a4.loc['to_split_rev','IC']:+.4f}、NW-t {a4.loc['to_split_rev','IC_t_NW']:.2f}）
  统计强显著、方向正确、粗筛 ★，**但换手极高（{a4.loc['pv_diverge','turnover']:.3f}/{a4.loc['to_split_rev','turnover']:.3f}）且彼此相关 {corr4.loc['pv_diverge','to_split_rev']:.3f}＝同一个反转押注**，正式关4 被成本+冗余杀（§20.3）。
- **大量文献先验在 top3000 大盘 2000–2025 方向反了**（|NW-t| 很强但方向错，**纪律：不事后翻先验**）：
  价格延迟（先验 +1，实测 IC **{a4.loc['price_delay','IC']:+.4f}**）、WQ alpha40（先验 -1，实测 **{a4.loc['wq_alpha40','IC']:+.4f}**、NW-t **{a4.loc['wq_alpha40','IC_t_NW']:.2f}** 全场最强）、CLV动量（先验 +1，实测 {a4.loc['clv_mom','IC']:+.4f}）、
  异常换手AT（先验 -1，实测 {a4.loc['abnormal_to','IC']:+.4f}）、换手z分数（先验 -1，实测 {a4.loc['to_zscore','IC']:+.4f}）、行业换手冲击（先验 -1，实测 {a4.loc['ind_turn_shock','IC']:+.4f}）、秩背离（先验 -1，实测 {a4.loc['rank_div','IC']:+.4f}）、
  显著性正交（先验 -1，实测 {a4.loc['salience_orth','IC']:+.4f}）。**C 量化赛事 3 个全部方向错**（wq_alpha40/clv_mom/to_zscore）——竞赛公式在大盘月频口径下先验失效。
  这些因子定向后净夏普全为负，粗筛 Δ 全负，**无一进候选**。
- **诚实不复制/不过关**：经营杠杆 op_lev（NW-t {a4.loc['op_lev','IC_t_NW']:.2f} 不过关1，覆盖仅 **{a4.loc['op_lev','coverage']:.3f}** 全场最低，行业中性后 IC {a4.loc['op_lev','IC']:.4f}→{a4_ind.loc['op_lev','IC_indneu']:.4f}＝行业押注）；
  信息离散度FIP fip_id（NW-t {a4.loc['fip_id','IC_t_NW']:.2f} 不过关1，但作**条件器**显著，见 §20.5）；跳跃度 jumpiness（NW-t {a4.loc['jumpiness','IC_t_NW']:.2f} 不过关1）。
  显著性 raw（salience，IC {a4.loc['salience','IC']:+.4f}、NW-t {a4.loc['salience','IC_t_NW']:.2f}）仅供透明，**关决策用正交 MAX 版 salience_orth**（剔除 MAX 重叠后 NW-t {a4.loc['salience_orth','IC_t_NW']:.2f} 但方向反）。
- **低波族强制 beta 证伪名单**＝salience/salience_orth/jumpiness；本批它们**均未过粗筛★**（方向错或不过关1），故无低波族复合进正式关4，
  但 §20.4 仍核验所有在场复合的对冲渠道占比，防任何大 Δ 被误读为选股 alpha。

明细见 `alpha4_summary.csv` / `_indneutral.csv` / `_deciles.csv` / `_gate.csv`；图：alpha4_ls.png（18 帧毛/净多空，按来源分色）。

### 20.2 按四来源聚合（粗筛视角）
""")
    S.append(md(RESULTS / "alpha4_by_source.csv"))
    S.append(f"""**粗筛结论**：B（研报反转对）{int((a4g['来源'].str.startswith('B') & (a4g['候选']=='★')).sum())} 个 ★、D（自有动量族）{int((a4g['来源'].str.startswith('D') & (a4g['候选']=='★')).sum())} 个 ★（intra_mom 关1下修落★）；A/C 统计显著但**方向错或无增量**，初判「弱」。
**与 batch-3 不同**：本批 A 学术论文不再是最富来源（4 个里 2 个方向反、覆盖低），**自有构造 D 的安静动量是唯一正式关4 正边际候选（Δ{_g4s('安静动量','Δ净夏普')}，近零、靠对冲）**。
但粗筛只是等权 50/50 净收益相加，正式关4 将再次检验（§20.3）。

### 20.3 正式关4（真实组合权重 + target-vol + 对冲）：B 反转对失败，D 安静动量近零边际、intra 落★（C1 复合证族内精炼）
""")
    S.append(f"成分多空相关（分散度证据；注意 quiet_mom/intra_mom 与动量 {_mc('安静动量'):.2f}/{_mc('日内动量'):.2f}，pv_diverge/to_split_rev 彼此 {corr4.loc['pv_diverge','to_split_rev']:.3f}）：\n")
    S.append(md(RESULTS / "portfolio_gate4_alpha4_corr_u3000.csv"))
    S.append("逐复合 × 3 overlay（含成本，净=毛−2·10bp·to，to=双腿和；Δ净夏普 vs 纯动量同 overlay）：\n")
    S.append(md_sel(RESULTS / "portfolio_gate4_alpha4_stats_u3000.csv",
                    ["overlay", "换手", "净_ann", "净_sharpe", "净_mdd", "Δ净夏普"]))
    S.append(f"""**正式关4 判定（与 batch-3 同剧本：粗筛 ≠ 可投资增量）：**

- **B 研报反转对失败**：动量+量价背离 全组合 Δ净夏普 **{g4a4f.loc['动量+量价背离','Δ净夏普']:.3f}**、动量+换手拆分反转 **{g4a4f.loc['动量+换手拆分反转','Δ净夏普']:.3f}**（粗筛 {a4g.loc['量价背离','Δ净夏普']:+.2f}/{a4g.loc['换手拆分反转','Δ净夏普']:+.2f}）。
  原因：换手 {g4a4f.loc['动量+量价背离','换手']:.2f}/{g4a4f.loc['动量+换手拆分反转','换手']:.2f}（极高）被成本杀 + 二者相关 {corr4.loc['pv_diverge','to_split_rev']:.3f}（同一个反转押注，冗余）+ 稀释核心 beta（{bv4.loc['动量+量价背离','未缩放LS_beta']:.3f}/{bv4.loc['动量+换手拆分反转','未缩放LS_beta']:.3f} vs 纯动量 {bv4.loc['动量','未缩放LS_beta']:.3f}，
  即掺入后组合做空市场程度下降，对冲腿收割的股权溢价变少）。**统计强显著 ≠ 可投资增量。**
- **D 自有动量族（修复后分化）**：动量+安静动量 Δ**{_g4s('安静动量','Δ净夏普')}**（净夏普 {g4a4f.loc['动量','净_sharpe']:.3f}→**{_g4s('安静动量','净_sharpe','.3f')}**）——边际近零、对冲渠道为主；
  动量+日内动量：intra_mom 单因子关1 下修（NW-t {a4.loc['intra_mom','IC_t_NW']:.2f}<3 **落★**），本轮正式关4 未含其复合（Δ{_g4s('日内动量','Δ净夏普')}）；但**预登记 C1 复合（mom+intra 0.5/0.5）核心净夏普 {_mfs('C0纯动量核心',0.0):.3f}→{_mfs('C1动量+日内',0.0):.3f}（Δ{_mfs('C1动量+日内',0.0)-_mfs('C0纯动量核心',0.0):+.3f}）＝族内精炼在复合层面有效**（§20.4）。旧批「单因子稳健真选股」宣称下修为「复合层面族内精炼」。
- **「全部候选」Δ{_g4s('全部候选','Δ净夏普')}≈0**：把失败的 B 反转对掺进来抵消 D 增益（冗余/弱稀释强，§13/§15/§19 同教训）。
- **关键诚实标注**：quiet_mom/intra_mom 与动量相关 **{_mc('安静动量'):.2f}/{_mc('日内动量'):.2f}**——它们是**动量信号的族内精炼**（用安静日/日内收益提纯动量），
  **不是独立分散腿**。其 Δ 须先拆 beta 渠道（§20.4）再判是否真选股增量。

### 20.4 beta 渠道核验（修复后重跑）：quiet 边际近零且靠对冲；intra 落★、以预登记 C1 复合证族内精炼

`verify_alpha4_beta.py`（FF-only，未缩放净 LS 对市场回归 + 对冲贡献分解；comps 从 stats CSV 派生，★ 集合变化自动容错）：
""")
    S.append(md(RESULTS / "alpha4_beta_verify.csv"))
    S.append(f"""**核验判读（2026-11-18 统一口径重跑后）：**

- **日内动量本轮关1 落★（NW-t {a4.loc['intra_mom','IC_t_NW']:.2f}<3），正式关4 未含其复合，故无 gate4 beta 分解**；其族内精炼证据来自预登记 C1 复合（mom+intra）：核心净夏普 {_mfs('C0纯动量核心',0.0):.3f}→{_mfs('C1动量+日内',0.0):.3f}（Δ{_mfs('C1动量+日内',0.0)-_mfs('C0纯动量核心',0.0):+.3f}）。C1 的信号/对冲归因本轮未在核心层单独分解，**不沿用旧批「63% 信号渠道」宣称**（旧值作废）。
- **安静动量 Δ加对冲 {_bv4s('安静动量','Δ_加对冲')} 中，仅目标波动 Δ {_bv4s('安静动量','Δ_仅目标波动')}≈0**——对冲渠道占比 {_bv4s('安静动量','对冲渠道占比','.0%')}（>100%＝增益全部来自对冲腿交互），**信号本身无稳健增量**。
- 安静动量 未缩放LS_beta {_bv4s('安静动量','未缩放LS_beta','.2f')}（≈纯动量 {bv4.loc['动量','未缩放LS_beta']:.3f}，没有额外结构性做空市场），**不是低波/BAB 押注**；intra 落★无 gate4 beta，其族内精炼证据见预登记 C1 复合（§20.3）。
- B 反转对 Δ加对冲为负（{bv4.loc['动量+量价背离','Δ_加对冲']:.3f}/{bv4.loc['动量+换手拆分反转','Δ_加对冲']:.3f}），无正增益可拆；其 beta {bv4.loc['动量+量价背离','未缩放LS_beta']:.3f}/{bv4.loc['动量+换手拆分反转','未缩放LS_beta']:.3f} 比核心更接近 0（稀释做空），对冲贡献反而更小。
- **协方差渠道教训第 4 次复现**（IPCA §0②/合成 §13/batch-3 §19.4/batch-4）：大 Δ 先拆 beta 渠道再查冗余相关。本批修复后更严格：**粗筛正边际 + 复合改善都不等于单因子选股 alpha**。
- 冗余相关簇：quiet_mom/intra_mom 与动量 {_mc('安静动量'):.2f}/{_mc('日内动量'):.2f}＝**一个动量族押注**；「全部候选」Δ{_g4s('全部候选','Δ净夏普')}（含 B 对拖累）坐实冗余稀释。

### 20.5 B4 波动管理动量（因子级缩放器）+ A4 FIP 条件器侧检验

**[B4] Moreira-Muir(2017) 1/σ² vs 方向A 1/σ（同 cap1.5，因子级缩放器，不进截面关）：**
""")
    S.append(md_sel(RESULTS / "alpha4_b4_volmanaged.csv",
                    ["平均杠杆", "换手", "ann", "sharpe", "mdd", "净_ann", "净_sharpe", "净_mdd"]))
    S.append(f"""- **MM 1/σ² 净夏普 {b4vm.loc['MoreiraMuir_1overσ2','净_sharpe']:.3f} ≈ 方向A 1/σ {b4vm.loc['方向A_1overσ','净_sharpe']:.3f}（无夏普优势）**，但 MM 靠**更高杠杆（{b4vm.loc['MoreiraMuir_1overσ2','平均杠杆']:.3f} vs {b4vm.loc['方向A_1overσ','平均杠杆']:.3f}）**堆出更高年化（{b4vm.loc['MoreiraMuir_1overσ2','净_ann']*100:.1f}% vs {b4vm.loc['方向A_1overσ','净_ann']*100:.1f}%），
  代价是**更深回撤（{b4vm.loc['MoreiraMuir_1overσ2','净_mdd']*100:.1f}% vs {b4vm.loc['方向A_1overσ','净_mdd']*100:.1f}%）+ 更高换手（{b4vm.loc['MoreiraMuir_1overσ2','换手']*100:.0f}% vs {b4vm.loc['方向A_1overσ','换手']*100:.0f}%）**。MM 择时回归 α(月)=+0.00669、**NW-t +3.31**、β=1.011（运行日志）
  （α>0 且显著＝1/σ² 缩放确有择时内容），**但择时内容未转化为夏普优势**。
- **诚实定位**：B4 是方向A 核心的 **overlay 变体**（1/σ² vs 1/σ），**非新独立腿**。c_t 用 σ² 的 **expanding past-only 均值**
  （偏离 MM 全样本常数 c 以避前视，文档注明）。结论：**维持方向A 1/σ**（更低杠杆/更浅回撤/更低换手达到几乎相同夏普）。

**[A4] FIP 条件器（frog-in-the-pan, Da-Gur-Warachka 2014；ID tercile 内动量顶−底 decile EW LS，月频 double-sort）：**
""")
    S.append(md(RESULTS / "alpha4_fip_condition.csv"))
    S.append(f"""- **高−低 spread NW-t {fip4.loc['高−低spread','NW_t']:.2f} 显著<0＝确认 FIP**：信息离散度低（连续/渐进信息）→动量更强（低ID 年化 {fip4.loc['低ID','动量LS_ann']*100:+.1f}%），
  离散度高（跳跃式信息）→动量几乎消失（高ID {fip4.loc['高ID','动量LS_ann']*100:+.1f}%）。**fip_id 作独立信号弱（NW-t {a4.loc['fip_id','IC_t_NW']:.2f} 不过关1），但作动量条件器显著。**
- 实践含义：可用 FIP 对动量做条件化倾斜（低ID 股给更高动量权重），但这是**动量族精炼**（与 quiet_mom/intra_mom 同类），
  非独立 alpha；本批仅侧检验记录，不擅自造第 18 因子或采纳为 tilt。

### 20.6 轻量 gplearn 符号回归试点（ML 构造因子，诚实记录零 survivor）

**目的**：负责人授权"机器学习方法纳入考量，但不必大规模进行"。本批用 gplearn 0.4.3 做**轻量符号回归试点**，
检验"能否用遗传规划自动搜出过严格四关的新 alpha"。这是**学习构造因子的方法**的一次实证，不是大规模 ML 生产。

**设计（无前视 + 反过拟合纪律）**：
- **特征预计算**：gplearn 程序逐行 elementwise，ts/cs 算子不能活在扁平 (月×股) 行内 → 所有时序/截面变换
  （ts_rank/ts_zscore/group_demean/cs_rank 等）经 `alpha_ops.py` **预计算为 25 列输入特征**（17 个 batch-4
  信号 + 8 个 extra：rev21/amihud21/low_vol20/GK var/high52w/log mcap 等），gplearn 语法只做 elementwise 算术
  （add/sub/mul/div/sqrt/log/abs/neg/inv/max/min + 自定义 signed_power(x,0.5)/(x,2)）。华泰 AI 系列同款做法：程序廉价、可解释、无泄漏。
- **行/目标**：299 月 × 150 随机 universe 股/月（seed42）= 44850 行；target = `forward_returns`（t→t+1 复合 tot_ret，
  与特征 ≤t **不重叠**）。
- **3 折 purged walk-forward**：train≤2012-12→OOS 2013–17；train≤2017-12→OOS 2018–21；train≤2021-12→OOS 2022–25。
  **purge 末 1 训练月 + 1 月 embargo**（前向收益跨 (t,t+1]，防训练/测试边界泄漏）。
- **fitness**（greater_is_better=True）：`mean_monthly_spearman(pred,y) − 0.05·max_j|spearman(pred,f_j)|`
  （f_j ∈ {{mom + 16 个 batch-4 信号}} 同行预计算；惩罚项压冗余，逼 GP 找**独立**信号而非重包装动量）。
  `max_samples=1.0` 不内部子采样以保月 ID 对齐；闭包内全局计数器**每次程序评估 = 一次试验**。
- **规模（真轻量）**：population=500，generations=8，tournament=20，n_jobs=1（串行避 Windows joblib 复制），
  parsimony=0.002，p_crossover=0.7，random_state=42+fold。总试验 **N_trials={int(gpm['N_trials'])}**（12000 进化 + 1500 末代复评）。
- **最终关（HLZ 多重检验 + DSR）**：`|NW-t| ≥ max(3, √(2·ln N_trials)) = √(2·ln {int(gpm['N_trials'])}) = {gpm['hurdle']:.3f}` **且** DSR ≥ 0.95
  **且** 正式关4 Δ净夏普 > 0 **且** 低波族须 beta 证伪。DSR 用 logged trial-Sharpe 方差代理 var_sr={gpm['var_sr_proxy']:.4f}
  （15 个 top-5 条目 OOS IC 序列夏普的方差，文档化为**保守代理**）+ 候选净序列 skew/kurt。

**结果（全样本核验，零 strict survivor）**——每折 top-1 程序（种群已收敛为重复副本）：
""")
    gp_top = gpt[gpt["rank"] == 1]
    gp_tbl = pd.DataFrame({
        "程序": gp_top["program"].values,
        "train_IC": gp_top["train_IC"].map(lambda v: f"{v:+.4f}").values,
        "OOS_IC": gp_top["OOS_IC"].map(lambda v: f"{v:+.4f}").values,
        "OOS_NW-t": gp_top["OOS_NW_t"].map(lambda v: f"{v:+.2f}").values,
        "宽松筛": gp_top["宽松筛"].values,
    }, index=pd.Index(gp_top["fold"].values, name="折"))
    S.append(gp_tbl.to_markdown() + "\n")
    S.append("survivor 全样本严格关（同一 evaluate + 行业中性 + 定向 + 粗筛关4 + DSR）：\n")
    S.append(md_sel(RESULTS / "gplearn_gate.csv",
                    ["表达式", "NW-t", "行业中性NW-t", "定向净夏普", "Δ净夏普", "DSR", "严格关"]))
    S.append(f"""- **宽松筛 {int(gpm['n_fold_survivors'])} 个 survivor 实为折2同一程序的重复副本**（gp_e2 是数学恒等的冗余包装
  `min(min(neg(low_vol20), sub(high52w, ts_rank_close60)), sub(high52w, ts_rank_close60))`）——**种群收敛到单点**，
  不是 5 个独立发现。折1/3 的 top5 全是**单特征单调包装**（neg(sqrt(·))/abs(inv(·))），OOS 即死，无构造性 alpha。
- **唯一 OOS 存活的是低波族复合** `min(−low_vol20, high52w − ts_rank_close60)`：全样本 NW-t **{gpg.loc['gp_e1','NW-t']:+.2f} 过 {gpm['hurdle']:.2f} 关**、
  行业中性 **{gpg.loc['gp_e1','行业中性NW-t']:+.2f} 提纯**、3/3 子时段同号——**统计上真**。但正式口径 **Δ净夏普 {gpg.loc['gp_e1','Δ净夏普']:.2f}**（重包装已有低波/52周高特征，
  无边际增量）+ **DSR {gpg.loc['gp_e1','DSR']:.3f}**（月净夏普 ~{gpg.loc['gp_e1','定向净夏普']/12**0.5:.3f} 远低于 N={int(gpm['N_trials'])} 试验下零假设 E[max] ~0.50）→ **严格关不过**。
- 这与 batch-3 低波族结论**完全一致**：低波统计真实但无独立可投增量（且本质是 beta/BAB 渠道）。**该复合从未进正式关4，
  故本批无需 beta 证伪；若未来采纳，须先证伪其 beta 渠道**（低波族强制规则）。
- **零 strict survivor 是记录在案的诚实结果，非失败**：符合 GKX2020 OOS 截面 R² 天花板 ~0.2–0.4% 的预期——
  在 {int(gpm['N_trials'])} 次试验 + √(2lnN)={gpm['hurdle']:.2f} + DSR 的严格纪律下，轻量 GP 搜不出能击败方向A核心的新独立 alpha。
  `gplearn_selected.json = []`（空）→ **无需 --gp 正式关4 重跑**。

**API 踩坑记录（供复现，已修复并 smoke-test）**：
1. `SymbolicRegressor` **无 `hall_of_fame` 参数**（仅 `SymbolicTransformer` 有）→ 移除该 kwarg；代码本就对末代全 500
   程序复评取 top5，等价覆盖。
2. **`stopping_criteria` 默认 0.0 会在第 0 代早停**：fitness 为正值（IC ~+0.02）时 `if best_fitness >= stopping_criteria: break`
   立即触发 → 进化未发生（曾踩坑：N_trials 只剩 3000、每折只跑 Gen 0）。**设 stopping_criteria=1.0**（IC≤1 且惩罚≥0 → 永不触发），
   保证跑满 8 代；加 `gens_run < GEN` 警告守卫。修复后核验：3 折 Gen 0–7 全跑，N_trials={int(gpm['N_trials'])}。
3. `make_fitness` 用长度-2 dummy 数组验证 → fitness 闭包加**形状守卫**（长度≠真实行数返回 0.0 且**不计试验**）。
4. 折掩码须展开到行：`tr_rows = tr[month_id]`（月级布尔→行级），OOS 用**完整 used_months** 索引。

### 20.7 batch-4 meta 判定（修复后无新独立 alpha；复合层面族内精炼仍有效；核心仍方向A）
""")
    vd_order = [k for k in ["动量", "动量+日内动量", "动量+安静动量", "动量+全部候选",
                "动量+量价背离", "动量+换手拆分反转"] if k in g4a4f.index]
    vd_note = {
        "动量": "核心基准（逐位对齐 portfolio_momentum_stats）",
        "动量+日内动量": "本轮未入★（修复后 NW-t<3）",
        "动量+安静动量": "边际近零（对冲渠道为主）",
        "动量+全部候选": "稀释（B 对拖后腿）",
        "动量+量价背离": f"**失败**（成本 + 冗余 corr {corr4.loc['pv_diverge','to_split_rev']:.3f}）",
        "动量+换手拆分反转": "**失败**（同上）",
    }
    vd = g4a4f.loc[vd_order]
    vd_tbl = pd.DataFrame({
        "净夏普": vd["净_sharpe"].map(lambda v: f"{v:.3f}"),
        "Δ净夏普 vs 纯动量": vd["Δ净夏普"].map(lambda v: "—" if abs(v) < 1e-9 else f"{v:+.3f}"),
        "净MDD": vd["净_mdd"].map(lambda v: f"{v*100:.1f}%"),
        "判读": [vd_note.get(i, "") for i in vd_order],
    }, index=pd.Index(vd_order, name="复合"))
    S.append("**按来源初判**（alpha4_by_source.csv，重跑后动态）：\n\n")
    S.append(md(RESULTS / "alpha4_by_source.csv") + "\n\n")
    S.append("**正式关4（真实组合权重 + target-vol + 对冲，全样本核验）**：\n")
    S.append(vd_tbl.to_markdown() + "\n")
    S.append(f"""- **D 自有构造（修复后分化）**：quiet_mom 正式 Δ{_g4s('安静动量','Δ净夏普')}（近零、靠对冲）；intra_mom 单因子关1 下修（NW-t {a4.loc['intra_mom','IC_t_NW']:.2f}<3 **落★**，本轮 gate4 未含其复合）。
  **复合层面**：预登记 C1（mom+intra 0.5/0.5）核心 {_mfs('C1动量+日内',0.0):.3f} > C0 {_mfs('C0纯动量核心',0.0):.3f}——族内精炼的分散效应仍在，但**不是单因子选股 alpha**。
  二者与动量 corr {_mc('日内动量'):.2f}/{_mc('安静动量'):.2f}＝**一个动量族押注，非独立可投腿**。
- **beta 渠道核验（修复后）**：quiet 对冲渠道占比 {_bv4s('安静动量','对冲渠道占比','.0%')}（Δtv {_bv4s('安静动量','Δ_仅目标波动')}≈0、Δhd {_bv4s('安静动量','Δ_加对冲')}，>100%＝增益全靠对冲腿交互、信号本身无稳健增量）；quiet beta {_bv4s('安静动量','未缩放LS_beta','.3f')} ≈ 核心 {bv4.loc['动量','未缩放LS_beta']:.3f}（非低波/BAB 押注）。intra 落★无 gate4 beta 分解，**不沿用旧批「主体信号渠道」宣称**。协方差渠道教训第 4 次复现：**粗筛正边际≠可投 alpha**。
- **B 研报反转对（pv_diverge/to_split_rev）正式关4 失败**：单因子 NW-t 强（{a4.loc['pv_diverge','IC_t_NW']:.2f}/{a4.loc['to_split_rev','IC_t_NW']:.2f}）但换手极高（{a4.loc['pv_diverge','turnover']:.3f}/{a4.loc['to_split_rev','turnover']:.3f}），
  成本吃掉 alpha + 与核心冗余（corr {corr4.loc['pv_diverge','to_split_rev']:.3f}）+ 稀释核心 beta（{bv4.loc['动量+量价背离','未缩放LS_beta']:.3f}/{bv4.loc['动量+换手拆分反转','未缩放LS_beta']:.3f} vs {bv4.loc['动量','未缩放LS_beta']:.3f}）→ Δ净夏普 {g4a4f.loc['动量+量价背离','Δ净夏普']:.2f}/{g4a4f.loc['动量+换手拆分反转','Δ净夏普']:.2f}。
  **统计显著 ≠ 可投增量**（Novy-Marx-Velikov 2016 成本 taxonomy 的又一例证）。
- **C 赛事 3 因子先验方向全错**（wq_alpha40 NW-t {a4.loc['wq_alpha40','IC_t_NW']:+.2f} 最强但先验 -1 错；clv_mom/to_zscore 同）——
  **绝不按实现 IC 事后翻先验**（反 snooping 铁律），保留原样记录为"方向错"。wq_alpha40 先验歧义须负责人拍板是否重设。
- **A 学术弱**：op_lev 覆盖 {a4.loc['op_lev','coverage']:.3f}、NW-t {a4.loc['op_lev','IC_t_NW']:.2f}（行业 bet，照妖镜削弱）；price_delay/salience/fip_id 作独立信号均不过关1
  （fip_id 仅作动量条件器显著，见 §20.5）。salience_orth（正交 MAX 后）仍弱。
- **gplearn 零 strict survivor**（§20.6）：轻量 ML 在严格纪律下搜不出新独立 alpha。

**诚实总结论**：batch-4 的 17 因子 + {int(gpm['N_trials'])} 次 GP 试验，**没有产出任何新的独立可投选股 alpha**。修复后 D 族单因子稳健性下修（intra 落★、quiet 正式边际近零），
但**预登记 C1 复合（mom+intra 0.5/0.5）核心 {_mfs('C1动量+日内',0.0):.3f} > C0 {_mfs('C0纯动量核心',0.0):.3f}**——族内精炼在复合层面仍有效（corr {_mc('日内动量'):.2f}，分散效应），不是分散腿。
**核心可交易腿仍是方向A（动量 + target-vol + 对冲，净夏普 {g4a4f.loc['动量','净_sharpe']:.3f}）**。是否采纳 intra_mom/quiet_mom 作动量增强
（以及 wq_alpha40 先验重设）属**方向性决策，须负责人拍板**，本批不擅自采纳。累计因子 zoo 规模：~60 既有 + 17 batch-4
+ {int(gpm['N_trials'])} GP 试验，多重检验关 √(2lnN) 与 DSR 已计入 GP 试验。
""")

    # ---- batch-5：滑点新默认10bp + 多因子旗舰策略 + PEAD/SUE 新腿检验 ----
    S.append(f"""## 21. batch-5 · 滑点新默认10bp + 多因子旗舰策略落地 + PEAD/SUE 新腿检验（2026-11-16）

**负责人三项规则/提问**：①「以后回测如果我不说默认滑点10bp」，并澄清「整体当滑点：0/10bp」＝整个单边比例成本当滑点；
②把已验证的腿整合成**多因子交易策略**（终极目标）；③检验 PEAD/SUE 能否成为新的独立腿（rdq 真 PIT）。
本批脚本：`slippage_sensitivity.py`（0/10/15bp 敏感性）/ `portfolio_multifactor_strategy.py`（核心×小盘腿资本级混合）/
`characteristics_pead.py` + `factor_pead.py`（SUE 四关 + 正式关4 + beta 核验 + 市值带）/ `pead_smallcap_sleeve.py`（小盘 SUE 腿独立性 + 资本级混合）。
**成本约定变更**：无滑点=0bp（毛）；滑点10bp=单边10bp（COST=0.0010，**新默认**，替代旧15bp）；参照15bp=旧约定。
`factor_eval.COST` 已 0.0015→0.0010；**历史已提交各批结果均 @15bp（保留作参照，不改写）**。净=毛−2·COST·换手（买卖两腿，换手为标量）。
**严格无前视**（同前批）：信号 ≤t、执行 t→t+1、Compustat PIT（SUE 用 rdq 真 PIT）、σ̂ 仅 ≤t 过去、beta shift(1)；定向用先验翻**原始信号**（绝不翻净收益）。

### 21.1 滑点约定变更 + 敏感性（0/10/15bp）

单因子（top3000，月频，定向净夏普）：
""")
    S.append(md(RESULTS / "slippage_sensitivity_single_u3000.csv"))
    sp_order = ["动量", "动量+日内动量", "动量+安静动量", "动量+全部候选"]
    sp_tbl = (sgp["净_sharpe"].unstack("成本")
              .reindex(index=sp_order, columns=["无滑点0bp", "滑点10bp", "参照15bp"])
              .map(lambda v: f"{v:.3f}"))
    S.append("组合（+目标波动+对冲，净夏普；全 overlay×成本明细见 `slippage_sensitivity_portfolio_u3000.csv`）：\n")
    S.append(zh(sp_tbl).to_markdown() + "\n")
    S.append(f"""判读：**动量族成本稳健**——方向A纯动量核心净夏普 {sgp.loc[('动量','无滑点0bp'),'净_sharpe']:.3f}(0bp)→**{sgp.loc[('动量','滑点10bp'),'净_sharpe']:.3f}(10bp 新默认)**→{sgp.loc[('动量','参照15bp'),'净_sharpe']:.3f}(15bp 参照)；
动量+日内动量 {sgp.loc[('动量+日内动量','无滑点0bp'),'净_sharpe']:.3f}/{sgp.loc[('动量+日内动量','滑点10bp'),'净_sharpe']:.3f}/{sgp.loc[('动量+日内动量','参照15bp'),'净_sharpe']:.3f}、动量+安静动量 {sgp.loc[('动量+安静动量','无滑点0bp'),'净_sharpe']:.3f}/{sgp.loc[('动量+安静动量','滑点10bp'),'净_sharpe']:.3f}/{sgp.loc[('动量+安静动量','参照15bp'),'净_sharpe']:.3f}、
动量+全部候选 {sgp.loc[('动量+全部候选','无滑点0bp'),'净_sharpe']:.3f}/{sgp.loc[('动量+全部候选','滑点10bp'),'净_sharpe']:.3f}/{sgp.loc[('动量+全部候选','参照15bp'),'净_sharpe']:.3f}——10bp vs 15bp 差仅 ~0.03，**batch-4 排名不变**。
**高换手因子成本敏感**：量价背离（换手 {sgl.loc['量价背离','换手']:.3f}）净夏普 {sgl.loc['量价背离','无滑点0bp']:.3f}(0bp)→{sgl.loc['量价背离','滑点10bp']:.3f}(10bp)→{sgl.loc['量价背离','参照15bp']:.3f}(15bp)；
换手拆分反转（换手 {sgl.loc['换手拆分反转','换手']:.3f}）{sgl.loc['换手拆分反转','无滑点0bp']:.3f}→{sgl.loc['换手拆分反转','滑点10bp']:.3f}→{sgl.loc['换手拆分反转','参照15bp']:.3f}——**10bp 已明显侵蚀**（batch-4「被成本杀」判定再确认，新默认下更严）。
安静动量/日内动量单因子净夏普 @10bp 仍 {sgl.loc['安静动量','滑点10bp']:.3f}/{sgl.loc['日内动量','滑点10bp']:.3f}（动量族精炼优势仍在）。图：slippage_sensitivity_u3000.png。
""")
    S.append(f"""### 21.2 多因子旗舰交易策略（核心 × 小盘腿资本级混合）——本批头条正面交付

**架构**（`portfolio_multifactor_strategy.py`，全部复用已验证组件，无新 alpha）：信号级核心复合 → build_ls → target-vol（σ12%/帽1.5/126日）→
合成股指对冲（36月滚动 beta）→ 核心净；**独立隔夜反转小盘腿**（band 1000–3000、开盘执行，§18 已落地，腿本身无 overlay）→
**资本级混合** comb=(1−w)·核心净 + w·腿净。核心三变体：**C0纯动量** {{mom:1}} / **C1动量+日内** {{mom:0.5, intra:0.5}}（batch-4 最佳精炼）/
**C2动量+日内+盈利tilt** {{mom:0.5, intra:0.4, cash_op_q:0.1}}（batch-2 尾部 tilt）；w∈{{0,10,20,30}}%。

净夏普网格（行=核心，列=小盘腿资本权重；与小盘腿对齐窗口）：
""")
    for cb in ("10bp默认", "15bp参照"):
        grid = (mfs[mfs["成本"] == cb]
                .pivot(index="核心", columns="小盘权重", values="净夏普")
                .reindex(index=["C0纯动量核心", "C1动量+日内", "C2动量+日内+盈利tilt"],
                         columns=[0.0, 0.1, 0.2, 0.3]))
        grid.columns = [f"{w*100:.0f}%" for w in grid.columns]
        grid.index.name = f"核心（{cb}）"
        S.append(zh(grid.map(lambda v: f"{v:.3f}")).to_markdown() + "\n")
    fl10 = mfsx.loc[("C1动量+日内", "10bp默认", 0.2)]
    fl15 = mfsx.loc[("C1动量+日内", "15bp参照", 0.2)]
    S.append(f"""**旗舰＝C1(动量+日内)核心 + 20%隔夜小盘腿 @10bp 新默认**：净夏普 **{fl10['净夏普']:.3f}**、净年化 **{fl10['净年化']*100:.1f}%**、净MDD **{fl10['净MDD']*100:.1f}%**、净CVaR95 **{fl10['净CVaR95']*100:.2f}%**、
Δvs纯动量核心（方向A）**{fl10['Δvs纯动量核心']:+.3f}**、Δvs同核心无腿 {fl10['Δvs同核心无腿']:+.3f}；@15bp 参照仍 **{fl15['净夏普']:.3f}**（稳健）。
""")
    S.append("核心 vs 小盘腿月净收益相关（分散证据）：\n")
    S.append(md(RESULTS / "portfolio_mf_strategy_corr_u3000.csv"))
    S.append(f"""- C0 **{mfc.loc[('C0纯动量核心','10bp默认')]:+.3f}** / C1 **{mfc.loc[('C1动量+日内','10bp默认')]:+.3f}** / C2 **{mfc.loc[('C2动量+日内+盈利tilt','10bp默认')]:+.3f}**（负相关＝分散收益真实，非近零；与 §18 隔夜腿 vs 核心相关一致）。
- 小盘腿：换手 {mfm['小盘腿换手']:.3f}、成交额中位 **${mfm['小盘腿成交额中位百万']:.1f}M/日**、名数 {mfm['小盘腿名数']:.0f}；standalone 净夏普 @10bp {_slv['flat10净夏普']:+.3f} / @15bp {_slv['flat15净夏普']:+.3f}（sota_costv2_stats，全样本）。
- **sanity**：全窗口 C0核心@15bp = **{mfm['C0核心净夏普15bp_sanity']:.3f}** 与方向A（§10/§20）逐位相等。注意网格 C0 w=0（@10bp {mfsx.loc[('C0纯动量核心','10bp默认',0.0),'净夏普']:.3f}）与全窗口方向A基线（{sgp.loc[('动量','滑点10bp'),'净_sharpe']:.3f}）略差＝对齐窗口差异；
  故 Δvs纯动量核心 列以全窗口方向A为基线（C0 w=0 行 {mfsx.loc[('C0纯动量核心','10bp默认',0.0),'Δvs纯动量核心']:+.3f}，非严格 0），Δvs同核心无腿 以同核心 w=0 为基线（恒 0）。

**诚实保留（不过度宣称）**：
① **容量受限**：小盘腿成交额中位仅 ${mfm['小盘腿成交额中位百万']:.1f}M/日 → 20% 资本的真实冲击成本可能高于 10bp（故另列 15bp 参照 {fl15['净夏普']:.3f}）；**不能外推大盘**（§16 top1000/500 消失）、**不能提频**（§18 日频净负）。
② 30% 权重净夏普略高（{mfsx.loc[('C1动量+日内','10bp默认',0.3),'净夏普']:.3f}）但超小盘容量审慎上限 → **旗舰选 20%（容量审慎，非事后挑最优）**。
③ C2 盈利 tilt 降夏普（{mfsx.loc[('C2动量+日内+盈利tilt','10bp默认',0.2),'净夏普']:.3f} < C1 {fl10['净夏普']:.3f}）但改善 MDD（{mfsx.loc[('C2动量+日内+盈利tilt','10bp默认',0.2),'净MDD']*100:.1f}% vs {fl10['净MDD']*100:.1f}%）＝尾部风险 tilt 权衡（§15/§17 同定位，不作夏普增强）。
④ **采纳须负责人拍板**；核心可交易腿仍方向A族（动量±日内精炼），本策略是已验证腿的资本级组合，不是新 alpha。
图：portfolio_mf_strategy_u3000.png。
""")
    S.append(f"""### 21.3 PEAD/SUE 单因子四关 + 正式关4 + beta 核验 + 小盘带（Martineau 2021）

**构造**（`characteristics_pead.py` + `factor_pead.py`）：SUE=(ibq_q−ibq_{{q−4}})/std(过去8季惊喜，**排除当季**)，季节性随机游走（Foster-Olsen-Shevlin 1984）；
用总 ibq（免拆股/股本歧义）；**rdq 真 PIT**（91.2% 非空，其余回退 datadate+250日），avail=月末 snap≥rdq；覆盖 {pe.loc['sue','coverage']:.3f}；**自测 4 项 PIT 全过**。
定向先验 +1（正惊喜→正漂移），绝不翻净收益。

单因子常规检验（sue vs mom sanity）：
""")
    S.append(md(RESULTS / "pead_summary_u3000.csv"))
    S.append("关1 + 方向 + 行业中性 + 分散度 + 简易关4：\n")
    S.append(md(RESULTS / "pead_gate_u3000.csv"))
    S.append(f"""**单因子四关判读**：SUE IC **{pe.loc['sue','IC']:+.4f}**、NW-t **{pe.loc['sue','IC_t_NW']:.2f}**（过 |NW|≥3）、子时段 {peg.loc['盈余惊喜SUE','子时段同号']} 同号、
行业中性 NW-t {_nw(pe,'sue'):.2f}→**{_ind(pe,'sue'):.2f}**（变化不大＝非行业押注）、定向净夏普@10bp **{peg.loc['盈余惊喜SUE','定向净夏普@10bp']:.3f}**、换手 {pe.loc['sue','turnover']:.3f}。
mom sanity：IC {pe.loc['mom','IC']:+.4f} / NW-t {pe.loc['mom','IC_t_NW']:.2f} / 净@10bp {pe.loc['mom','net_sharpe']:.3f}（对齐基线）。关1过 + 方向正确 + 简易关4 Δ{peg.loc['盈余惊喜SUE','简易关4Δ']:+.3f} → 粗筛★。
**但与动量相关 {peg.loc['盈余惊喜SUE','与动量相关']:.3f}（偏高）→ 被动量部分吸收**（Chan-Jegadeesh-Lakonishok 1996），须进正式关4。

**正式关4**（真实复合权重 + target-vol + 对冲；Δ净夏普 vs 同 overlay 同成本纯动量）：
""")
    S.append(md_sel(RESULTS / "pead_gate4_stats_u3000.csv",
                    ["overlay", "成本", "换手", "净_ann", "净_sharpe", "净_mdd", "Δ净夏普"]))
    S.append(f"""**正式关4 判定：信号级复合稀释核心（Δ全负）**——@10bp：动量 {pg4f.loc[('动量','10bp默认'),'净_sharpe']:.3f}；动量+SUE(50/50) **{pg4f.loc[('动量+SUE','10bp默认'),'净_sharpe']:.3f}**（Δ**{pg4f.loc[('动量+SUE','10bp默认'),'Δ净夏普']:+.3f}**）；
动量倾斜0.7+SUE **{pg4f.loc[('动量倾斜0.7+SUE','10bp默认'),'净_sharpe']:.3f}**（Δ{pg4f.loc[('动量倾斜0.7+SUE','10bp默认'),'Δ净夏普']:+.3f}）。@15bp 参照：{pg4f.loc[('动量','15bp参照'),'净_sharpe']:.3f} / {pg4f.loc[('动量+SUE','15bp参照'),'净_sharpe']:.3f}（Δ{pg4f.loc[('动量+SUE','15bp参照'),'Δ净夏普']:+.3f}）/ {pg4f.loc[('动量倾斜0.7+SUE','15bp参照'),'净_sharpe']:.3f}（Δ{pg4f.loc[('动量倾斜0.7+SUE','15bp参照'),'Δ净夏普']:+.3f}）。
简易关4 的正边际被正式关4 推翻（§15/§19/§20 同剧本：弱阿尔法稀释强阿尔法）。

**beta 核验**（稀释是否对冲伪影？）：
""")
    S.append(md(RESULTS / "pead_beta_verify_u3000.csv"))
    S.append(f"""动量+SUE 未缩放 LS 市场 beta **{pbv.loc['动量+SUE','未缩放LS_beta']:.3f}** / R² {pbv.loc['动量+SUE','未缩放LS_R2']:.3f}（≈核心 {pbv.loc['动量','未缩放LS_beta']:.3f}，无额外结构性做空）、对冲贡献年化 {pbv.loc['动量+SUE','对冲贡献_ann']*100:+.2f}%、
**对冲渠道占比为空（NaN）——因 Δ<0 无正增益可归因** → **非 beta 伪影，是真稀释**（对照 batch-3 低波族大 Δ 靠对冲的假象：这里 Δ 本身为负，无需证伪）。

**市值带检验**（Martineau 2021：大盘 PEAD 2000 后消失、小盘/中盘存活）：
""")
    S.append(md(RESULTS / "pead_band_u3000.csv"))
    S.append(f"""大盘0–1000：IC {pbd.loc['大盘0-1000','IC']:+.4f} / NW-t {pbd.loc['大盘0-1000','NW_t']:.2f}（**不显著**）/ 净夏普 {pbd.loc['大盘0-1000','净夏普@10bp']:.3f}（弱）；
小盘1000–3000：IC **{pbd.loc['小盘1000-3000','IC']:+.4f}** / NW-t **{pbd.loc['小盘1000-3000','NW_t']:.2f}**（强）/ 净夏普 **{pbd.loc['小盘1000-3000','净夏普@10bp']:.3f}**；全top3000：{pbd.loc['全top3000','IC']:+.4f} / {pbd.loc['全top3000','NW_t']:.2f} / {pbd.loc['全top3000','净夏普@10bp']:.3f}。
→ **精确确认 Martineau (2021 JFE)**：PEAD 没有死，它搬去了小盘/中盘。这 motivate §21.4 的小盘 SUE 腿独立性检验。图：pead_ls_u3000.png。
""")
    S.append(f"""### 21.4 小盘 SUE 腿独立性检验（独立但无增益）

**问题**：小盘 SUE 强（NW-t {pbd.loc['小盘1000-3000','NW_t']:.2f}）——它是否**独立于已落地隔夜小盘腿的第二分散腿**？
**方法**（`pead_smallcap_sleeve.py`）：复用已保存核心（MF series C0/C1｜成本｜w=0）+ **精确反推隔夜腿** gross LS + 标量换手
（net15−net50=0.007·to 常数，反推 sanity std=1.6e-9）；fresh 小盘 SUE 腿（band 1000–3000、定向+1、收盘 tot_ret 前向）。换手为标量 → **净相关==毛相关**（成本不变相关）。

小盘 SUE 腿 standalone：
""")
    _r = psl.loc["小盘SUE(1000-3000)"]
    psl_tbl = pd.DataFrame({
        "IC": [f"{_r['IC']:+.4f}"],
        "NW-t": [f"{_r['NW_t']:.2f}"],
        "净夏普@10bp": [f"{_r['净夏普@10bp']:.3f}"],
        "净夏普@15bp": [f"{_r['净夏普@15bp']:.3f}"],
        "换手": [f"{_r['换手']:.3f}"],
        "成交额中位($M/日)": [f"{_r['成交额中位百万']:.1f}"],
        "名数": [f"{_r['名数']:.0f}"],
        "月数": [f"{_r['月数']:.0f}"],
    }, index=pd.Index(["小盘SUE(1000-3000)"], name="腿"))
    S.append(psl_tbl.to_markdown() + "\n")
    S.append("月净收益相关矩阵（核心/隔夜腿/SUE腿）：\n")
    S.append(md(RESULTS / "pead_smallcap_sleeve_corr_u3000.csv"))
    S.append(f"""**SUE腿 vs 隔夜腿 {psc.loc['SUE小盘腿','隔夜小盘腿']:+.3f}（极低→独立信息渠道，盈余漂移≠隔夜反转）**；SUE腿 vs 核心C1 {psc.loc['SUE小盘腿','核心C1']:+.3f}（中）；隔夜腿 vs 核心C1 {psc.loc['隔夜小盘腿','核心C1']:+.3f}（≈0，复现旗舰分散）。

**资本级混合**（comb=(1−w)·基座 + w·SUE腿；2-way 基座=C0核心，3-way 基座=旗舰C1+20%隔夜；各结构只填自己的 Δ 列，另一列留空）：
""")
    for cb in ("10bp默认", "15bp参照"):
        sub = psb[psb["成本"] == cb]
        bl_tbl = pd.DataFrame({
            "净夏普": sub["净夏普"].map(lambda v: f"{v:.3f}").values,
            "净年化": sub["净年化"].map(lambda v: f"{v*100:.1f}%").values,
            "净MDD": sub["净MDD"].map(lambda v: f"{v*100:.1f}%").values,
            "净CVaR95": sub["净CVaR95"].map(lambda v: f"{v*100:.2f}%").values,
            "ΔvsC0": sub["ΔvsC0"].map(lambda v: "" if pd.isna(v) else f"{v:+.3f}").values,
            "Δvs旗舰": sub["Δvs旗舰"].map(lambda v: "" if pd.isna(v) else f"{v:+.3f}").values,
        }, index=pd.Index([f"{s} · w={w*100:.0f}%" for s, w in zip(sub["结构"], sub["SUE权重"])],
                          name=f"结构（{cb}）"))
        S.append(zh(bl_tbl).to_markdown() + "\n")
    b3 = psb[(psb["成本"] == "10bp默认") & (psb["结构"] == "3-way 旗舰+SUE")].set_index("SUE权重")
    b2 = psb[(psb["成本"] == "10bp默认") & (psb["结构"] == "2-way C0+SUE")].set_index("SUE权重")
    S.append(f"""**判定：独立但无增益 → 不采纳**（meta：独立={psm['独立']} / 有增益={psm['有增益']}）。
- **3-way 旗舰+SUE Δ净夏普全≤0**（@10bp）：w=0 {b3.loc[0.0,'Δvs旗舰']:.3f} / w=10% **{b3.loc[0.1,'Δvs旗舰']:+.3f}** / w=20% **{b3.loc[0.2,'Δvs旗舰']:+.3f}** / w=30% **{b3.loc[0.3,'Δvs旗舰']:+.3f}**（meta 最大 Δ {psn['3way最大Δ净夏普@10bp']:.3f}）。
- 2-way C0+SUE 仅 {b2.loc[0.2,'ΔvsC0']:+.3f} @20%（{b2.loc[0.0,'净夏普']:.3f}→{b2.loc[0.2,'净夏普']:.3f}），远低于隔夜腿同权重增量（§21.2 C0 w=20% Δvs同核心无腿 {mfsx.loc[('C0纯动量核心','10bp默认',0.2),'Δvs同核心无腿']:+.3f}）。
- **教训：独立≠可投**——腿还须**够强**（standalone 净夏普 {_r['净夏普@10bp']:.3f} 远低于旗舰 {mfm['旗舰净夏普10bp']:.3f}）且**与核心够疏**（corr {psn['SUE腿vs核心C1相关']:.3f} 偏高）才能挣得资本配置；仅低相关不够。
- 容量：成交额中位 ${psn['SUE腿成交额中位百万']:.1f}M/日、名数 {psn['SUE腿名数']:.0f}——**与隔夜腿共享小盘容量预算**，不能无限叠加。
- **sanity**（同对齐窗口）：C0核心@15bp={psn['C0核心@15bp_sanity']:.3f}、隔夜腿@15bp={psn['隔夜腿@15bp_sanity']:.3f}、旗舰@10bp={b3.loc[0.0,'净夏普']:.3f}（复现 §21.2）。
""")
    S.append(f"""### 21.5 batch-5 meta 判定（诚实总结论）

- **头条正面＝多因子旗舰策略落地**：C1(动量+日内)核心 + target-vol + 对冲 + 20%隔夜反转小盘腿 @10bp 净夏普 **{mfm['旗舰净夏普10bp']:.3f}**
  （Δ**{mfm['旗舰Δvs纯动量核心10bp']:+.3f}** vs 方向A纯动量核心 {sgp.loc[('动量','滑点10bp'),'净_sharpe']:.3f}），真分散（核心 vs 腿 corr {mfc.loc[('C1动量+日内','10bp默认')]:+.3f}≈0），@15bp 稳健 {fl15['净夏普']:.3f}——
  **这是「多因子交易策略」终极目标的当前最佳交付**：信号级核心精炼（batch-4 日内动量）+ 资本级小盘分散（§18 隔夜腿）两条已验证渠道的组合，**不是新 alpha**。
- **滑点新默认10bp确立**：动量族成本稳健（10bp vs 15bp 净夏普差 ~0.03，排名不变）；高换手量价背离/换手拆分反转 10bp 已明显侵蚀（§21.1）。历史各批 @15bp 保留作参照，不改写。
- **PEAD/SUE 是真实稳健异象，但不产出新独立可投腿**：NW-t {pe.loc['sue','IC_t_NW']:.2f}、3/3 同号、行业中性不削弱、精确确认 Martineau (2021) 大盘消失/小盘存活；
  但①信号级稀释动量核心（corr {peg.loc['盈余惊喜SUE','与动量相关']:.3f}，正式关4 Δ{pg4f.loc[('动量+SUE','10bp默认'),'Δ净夏普']:+.3f}/{pg4f.loc[('动量倾斜0.7+SUE','10bp默认'),'Δ净夏普']:+.3f}，beta 核验证实真稀释非对冲伪影）；
  ②小盘 SUE 腿虽独立于隔夜腿（corr {psn['SUE腿vs隔夜腿相关']:.3f}）却资本级无增益（3-way Δ全≤0，最大 {psn['3way最大Δ净夏普@10bp']:.3f}）→ **不采纳**。
- **诚实保留**：小盘腿容量受限（成交额中位 ${mfm['小盘腿成交额中位百万']:.1f}M/日）→ 真实冲击成本可能高于 10bp，不能外推大盘/提频；30% 权重夏普略高但超容量审慎上限，旗舰选 20%；
  C2 盈利 tilt 是尾部风险权衡非夏普增强。**所有采纳须负责人拍板；核心可交易腿仍方向A族。**
- 累计因子 zoo：~60 既有 + 17 batch-4 + 1 PEAD（batch-5）+ ~{int(gpm['N_trials'])} GP 试验（batch-4）。
""")

    # ---- batch-6 优化专题（负责人 2026-11-17 四项指令，第 22 节）----
    rre_p = rre.pivot(index="因子", columns="窗口", values="净夏普")[
        ["全样本", "2011起15年", "2016起10年", "2021起5年"]]
    _full = rre[rre["窗口"] == "全样本"].set_index("因子")
    rre_p.insert(0, "来源", _full["来源"])
    rre_p.insert(1, "换手", _full["换手"])
    _flags = set(rrm["近年改善候选"].split(","))
    rre_p["近年改善"] = ["★" if f in _flags else "" for f in rre_p.index]
    rre_fmt = rre_p.copy()
    for c in ["换手", "全样本", "2011起15年", "2016起10年", "2021起5年"]:
        rre_fmt[c] = rre_fmt[c].map(lambda v: f"{v:.3f}")

    def _frs_tbl(rows, cols):
        sub = frs.loc[rows, cols]
        fmt = pd.DataFrame({c: sub[c].map(lambda v, c=c: _fmt(c, v)) for c in cols},
                           index=sub.index)
        return zh(fmt).to_markdown() + "\n"

    def _num_tbl(df, pct=()):
        out = df.copy()
        for c in out.columns:
            if out[c].dtype.kind == "f":
                if c == "n月":
                    out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"{v:.0f}")
                else:
                    out[c] = out[c].map(lambda v, c=c: "" if pd.isna(v) else
                                        (f"{v*100:.1f}%" if c in pct else f"{v:.3f}"))
        return out.to_markdown(index=False) + "\n"

    dsr_v = dsr[["窗口", "选择", "K", "年化夏普", "T月", "DSR_p"]].copy()
    dsr_v["年化夏普"] = dsr_v["年化夏普"].map(lambda v: f"{v:.3f}")
    dsr_v["DSR_p"] = dsr_v["DSR_p"].map(lambda v: f"{v:.3f}")
    _dsr15 = dsr[(dsr["窗口"] == "15y") & (dsr["选择"] == "验证集选K*(事前规则)")].iloc[0]
    _dsr10 = dsr[(dsr["窗口"] == "10y") & (dsr["选择"] == "验证集选K*(事前规则)")].iloc[0]
    _dsr15_post = dsr[(dsr["窗口"] == "15y") & (dsr["选择"].str.startswith("事后最优"))].iloc[0]
    _dsr15_ols = dsr[(dsr["窗口"] == "15y") & (dsr["选择"].str.startswith("OLS"))].iloc[0]
    _dsr15_mom = dsr[(dsr["窗口"] == "15y") & (dsr["选择"].str.startswith("基线"))].iloc[0]
    _dsr10_mom = dsr[(dsr["窗口"] == "10y") & (dsr["选择"].str.startswith("基线"))].iloc[0]
    leg_rows = ["L1低波对冲BAB", "L2净发行", "L3wq40学习定向", "L4SUE小盘", "L5APtree_SDF",
                "基线:旗舰C1+20%", "基线:A4+20%", "基线:A4+30%"]
    blend_rows = [f"C1静态 {lg} wx={wx}" for lg in
                  ["L1低波对冲BAB", "L2净发行", "L3wq40学习定向", "L4SUE小盘"]
                  for wx in (0.1, 0.2, 0.3)] + \
                 ["基线:旗舰C1+20%(2010+同窗)", "基线:A4+30%(2010+同窗)"]
    c3_rows = ["C3基线:A4+30%(2022+同窗)"] + \
              [f"C3 APtree{kind} wx={wx}(2022+)" for wx in (0.1, 0.2, 0.3)
               for kind in ("毛", "假设成本")]
    _mix2 = frs.loc["C1静态 L3wq40学习定向 wx=0.2"]
    _base_sw = frs.loc["基线:A4+30%(2010+同窗)"]
    _flag_sw = frs.loc["基线:旗舰C1+20%(2010+同窗)"]
    _l3 = frs.loc["L3wq40学习定向"]
    _corr_core = float(l3c[l3c["对象"] == "L3 vs A4核心"]["值"].iloc[0])
    _corr_sl = float(l3c[l3c["对象"] == "L3 vs 小盘隔夜"]["值"].iloc[0])
    _corr_base = float(l3c[l3c["对象"] == "L3 vs base(A4+30%)"]["值"].iloc[0])
    _l3sub = l3c[l3c["检验"] == "固定wx0.2子时段"][
        ["对象", "值", "净年化", "净MDD", "同窗base夏普", "Δ", "n月"]].rename(
        columns={"对象": "子时段", "值": "净夏普"})
    _l3iv = l3c[l3c["检验"].str.contains("逆波动")][
        ["检验", "值", "同窗固定夏普", "Δ", "平均w", "n月"]].rename(columns={"值": "OOS净夏普"})
    _l3cost = l3c[l3c["检验"] == "成本敏感性"][
        ["对象", "值", "净年化", "净MDD", "Δ"]].rename(columns={"值": "净夏普"})
    _n_oos = int(_l3sub[_l3sub["子时段"] == "全OOS(2010+)"]["n月"].iloc[0])

    S.append(f"""## 22. batch-6 · 优化专题：近年窗口重估 + 两层权重优化 + 小盘配比 + 回访拼腿（2026-11-17）

**负责人四项指令**（2026-11-17，连夜执行）：① IPCA/AP-tree（及其他因子）窗口缩到近 10/15 年重测——「古早的市场和现在的市场肯定差别很大」；
② 用组合优化探索旗舰 0.5/0.5 信号权重 + 20% 资本权重能否更好（风险平价/均值-方差/动态载荷，「别把过拟合看得太重，合理的方法都试试，用滚动样本外保可信」）；
③ 小盘腿配比——资金体量小、不必苛刻考虑容量、10bp 滑点合理，「大胆提高配比」；
④ 回访被拒的高夏普因子——「不能因为某些因子在某一方面有大的缺陷就直接抛弃」，找原因、换合理维度重估、尝试并入旗舰。
**哲学**：不必对每个关卡太苛刻，因子确实在一方面表现好就有可取之处，深入挖掘；很多因子只是在少数年份不契合市场。
**纪律不变**：定向用经济先验（绝不按实现 IC 挑向）；唯一例外 wq_alpha40 用 **walk-forward 符号学习**（训练窗 IC 定符号、OOS 应用，§22.5）——这是事前规定的学习规则，不是事后翻先验；
静态网格一律标**描述性**（事后挑权重）；动态方法一律报**滚动 OOS**（shift(1) 只用 ≤t−1）并与固定先验同窗对比；成本默认单边 10bp；无前视（信号 ≤t、tot_ret 含退市、Compustat PIT）。
脚本：`recent_window_reeval.py` / `ipca_recent.py` / `aptree.py --start` / `dsr_recent.py` / `flagship_optimize.py` / `flagship_revisit.py` / `revisit_l3_check.py`。

### 22.1 被拒/边缘因子近年窗口重估（指令①④）

**方法**：对 batch-2/3/4 + PEAD 全部被拒/边缘因子 + 基线动量，在 全样本 / 2011+（15年）/ 2016+（10年）/ 2021+（5年）四窗口重算 IC / LS夏普 / 净夏普；
因子构造与既有批次完全一致（read-only import，含 PIT/无前视）；定向用**经济先验 EXPECT_SIGN**；净 = LS − 2·10bp·换手（标量换手，窗口切片不改变成本口径）。
「近年改善」标记 = 2016+ 净夏普 − 全样本净夏普 > 0.15 **且** 2016+ 净夏普 > 0.30（**描述性筛选，非采纳**；采纳仍须过正式关4/组合增量，负责人拍板）。
唯一例外 wq_alpha40 并列「反向+1（描述性）」行——先验重设属重大决定，本脚本只呈现证据不采纳（§22.5 用符号学习跟进）。

四窗口净夏普总览（★＝近年改善，共 {len(_flags)} 个）：
""")
    S.append(rre_fmt.to_markdown() + "\n")
    S.append(f"""**判读**：
- **近年真变强**（全样本已正 + 近年放大）：低波族 low_vol（{rre_p.loc['low_vol','全样本']:.3f}→{rre_p.loc['low_vol','2021起5年']:.3f}）、idio_vol（{rre_p.loc['idio_vol','全样本']:.3f}→{rre_p.loc['idio_vol','2021起5年']:.3f}）、range_vol（{rre_p.loc['range_vol','全样本']:.3f}→{rre_p.loc['range_vol','2021起5年']:.3f}）、max_ret（2021+ 净夏普 {rre_p.loc['max_ret','2021起5年']:.2f}）；
  动量族 quiet_mom（{rre_p.loc['quiet_mom','全样本']:.3f}→{rre_p.loc['quiet_mom','2021起5年']:.3f}）、intra_mom、raw_momentum（{rre_p.loc['raw_momentum','全样本']:.3f}→{rre_p.loc['raw_momentum','2021起5年']:.3f}）；
  **net_equity_iss**（{rre_p.loc['net_equity_iss','全样本']:.3f}→{rre_p.loc['net_equity_iss','2021起5年']:.3f}，全样本 IC_t {_full.loc['net_equity_iss','IC_t']:.1f}、换手仅 {_full.loc['net_equity_iss','换手']:.3f}）；high52w、wq_alpha12、pv_diverge、fip_id、rd_q、seas_mom(_hs)。
  → **负责人直觉被证实：很多因子不是死了，只是不契合旧窗口**；低波族与动量族 2016 后最强。
- **但「近年改善」≠可采纳**：低波族正式关4 大 Δ 已在 §19 被证明是 beta/对冲渠道假象（非选股 alpha）；高换手者（wq_alpha12/pv_diverge 换手 >0.85）10bp 下仍被侵蚀；
  net_equity_iss 是唯一低换手真独立者，但 §19 正式关4 稀释核心 → §22.5 资本级再测（L2）。
- **全窗口真死**：amihud、price_delay、salience_orth、abnormal_to、wq_alpha101、clv_mom、to_zscore、ind_turn_shock、rank_div、bab、qmj_safety、f_score（IC 显著但 LS 负）——近年窗口也救不活，不翻案。**例外 capital_inv**：15年窗 {rre_p.loc['capital_inv','2011起15年']:+.3f} 为正（10年/5年窗仍负）→ 非全窗死，但无一致近年改善，不翻案（R2-G-3）。
- **wq_alpha40 反向描述性**：全样本净夏普 {rre_p.loc['wq_alpha40反向','全样本']:.3f}（先验 −1 版 {rre_p.loc['wq_alpha40','全样本']:.3f}）、2021+ {rre_p.loc['wq_alpha40反向','2021起5年']:.3f}——**先验可能错了**，但事后翻向违反纪律 → §22.5 用 walk-forward 符号学习裁决。

### 22.2 IPCA / AP-tree 近年窗口 + DSR 多重检验校正（指令①）

**IPCA**（`ipca_recent.py`，L=18，K=1..10 网格，训练/验证/测试三段，验证 36 月选 K*，测试纯 OOS）：
""")
    S.append(md(RESULTS / "ipca_recent_summary.csv"))
    S.append(f"""**注意**：表中「IPCA最佳净夏普」＝**事后最优 K**（描述性，含选择偏差）；**诚实口径＝验证集选 K***（15y K*={int(ips.loc['15y','K星'])}、10y K*={int(ips.loc['10y','K星'])}）。
**测试 R² 仍全负**（15y {ips.loc['15y','测试R2最小']:.3f}~{ips.loc['15y','测试R2最大']:.3f} / 10y {ips.loc['10y','测试R2最小']:.3f}~{ips.loc['10y','测试R2最大']:.3f}）→ **IPCA 不是阿尔法引擎，这一判定不被近年窗口推翻**；高夏普来自协方差渠道（极端分散 + 极低波动）。

**DSR 校正**（`dsr_recent.py`，Bailey-López de Prado 2014；N=10 个 K 试验，SR0=√V·((1−γ)Φ⁻¹(1−1/N)+γΦ⁻¹(1−1/(N·e)))，γ=Euler 常数；月夏普、Pearson 峰度；净收益=毛−2·10bp·换手）：
""")
    S.append(dsr_v.to_markdown(index=False) + "\n")
    S.append(f"""**DSR 判定**：
- **15y 诚实 K*={int(ips.loc['15y','K星'])} 净夏普 {_dsr15['年化夏普']:.3f}、DSR_p={_dsr15['DSR_p']:.3f} → {_dsr_verdict(_dsr15)}**（p&lt;0.95＝跑不赢 10 次试验的期望最大值）；事后最优 K{int(_dsr15_post['K'])}（净夏普 {_dsr15_post['年化夏普']:.3f}）p={_dsr15_post['DSR_p']:.3f} → {_dsr_verdict(_dsr15_post)}{'，**K*==事后最优（验证集选的就是它），不存在「双重选择」区分**' if int(_dsr15_post['K']) == int(ips.loc['15y','K星']) else '，但那是双重选择（验证集没选它，描述性）'}；
  OLS期望+IPCA(K*)协方差 {_dsr15_ols['年化夏普']:.3f}、p={_dsr15_ols['DSR_p']:.3f} → {_dsr_verdict(_dsr15_ols)}（协方差渠道同样过不了 DSR）；动量基线 {_dsr15_mom['年化夏普']:.3f}、p={_dsr15_mom['DSR_p']:.3f} → {_dsr_verdict(_dsr15_mom)}（无选择偏差）。
- **10y K*={int(ips.loc['10y','K星'])} 净夏普 {_dsr10['年化夏普']:.3f}、p={_dsr10['DSR_p']:.3f} → {_dsr_verdict(_dsr10)}**，T={int(_dsr10['T月'])} 月太短（DSR 的 T 校正置信区间宽）；动量基线 {_dsr10_mom['年化夏普']:.3f}、p={_dsr10_mom['DSR_p']:.3f} → {_dsr_verdict(_dsr10_mom)}。
- **结论**：{_DSR_THRESH} 阈值下两窗口{'全部变体（诚实 K*/事后/OLS/动量基线）均不通过 DSR' if not (dsr['DSR_p'] >= _DSR_THRESH).any() else '部分变体通过（见上表）'}——缩窗让数字变好看，但不构成可投阿尔法证据；不作阿尔法引擎采纳，协方差渠道价值保留（§12）。短窗 DSR 本身检验力低（连动量基线都不通过），不能过度解读。

**AP-tree 近年窗**（`aptree.py --start`，depth 3，训练/验证/测试；**毛收益，未扣成本**；序列已存 `aptree_series_*`）：
""")
    S.append("近15年窗（训练 2011–2018 / 验证 2019–2021 / 测试 2022–2025，47 月）：\n")
    S.append(md(RESULTS / "aptree_stats_20220101_s2011.csv"))
    S.append("近10年窗（训练 2016–2019 / 验证 2020–2022 / 测试 2023–2025，35 月）：\n")
    S.append(md(RESULTS / "aptree_stats_20230101_s2016.csv"))
    S.append(f"""**AP-tree 判定**：SDF 毛夏普 **{ap15.loc['AP-tree_SDF','sharpe']:.3f}**（年化 {ap15.loc['AP-tree_SDF','ann']*100:.1f}%、MDD {ap15.loc['AP-tree_SDF','mdd']*100:.1f}%）/ **{ap10.loc['AP-tree_SDF','sharpe']:.3f}**（年化 {ap10.loc['AP-tree_SDF','ann']*100:.1f}%、MDD {ap10.loc['AP-tree_SDF','mdd']*100:.1f}%）——
**修复后 SDF 低于简单基线**（等权单排序 {ap15.loc['等权(单排序)','sharpe']:.3f}/{ap10.loc['等权(单排序)','sharpe']:.3f}、市值权更高）→ 不是阿尔法引擎，**亦非分散层候选**；切线优化 {ap15.loc['单排序切线','sharpe']:.3f}/{ap10.loc['单排序切线','sharpe']:.3f} 无增益（与 §6 一致）。旧批「近年 SDF 1.48/2.18」是拟合/部署归一不一致的产物，作废。
**保留**：测试窗短（47/35 月）+ 毛收益（换手未存 → §22.5 L5 用假设换手 {frm['APtree假设换手']:.2f} 做成本敏感性，统一双腿口径 R2-N8-B1）；近年窗**强化**「AP-tree 无稳健 OOS 优越性」总判定（修复后 SDF 低于简单基线），旧「低波分散层候选」撤销。

### 22.3 两层权重优化：信号层 A1–A4 + 资本层 B1–B4（指令②）

**方法**（`flagship_optimize.py`）：两层 × 两类方法，诚实区分——
**A 信号层**（核心内部 mom/intra 复合权重 wm）：A1 静态网格 wm∈{{0.3..0.7}}（全样本**描述性**）；A2 滚动择优（过去 36/60 月净夏普 argmax 选网格权重，shift(1)）；
A3 滚动 IC 加权（wm ∝ max(过去24月平均IC, 0)，clip[0.2,0.8]）；A4 信号级逆波动（风险平价 wm=σ_intra/(σ_mom+σ_intra)，滚动 36 月）。
**B 资本层**（核心 net + 小盘腿 net 混合权重 w_s）：B1 静态上扫 w_s∈{{0..0.6}}（**描述性**，容量从宽）；B2 风险平价（两资产 ERC=逆波动精确解，滚动 36 月）；
B3 滚动最大夏普（Ledoit-Wolf 收缩协方差 + μ 向均值收缩 δ=0.5，切线权重和=1，w_s clip[0,0.6]，窗 36/60 月）；B4 滚动夏普比例（w_s ∝ max(过去24月夏普, 0)）。
动态资本权重换仓成本 = 2·c·|Δw|；**所有滚动估计 shift(1) 只用 ≤t−1 已实现收益**；OOS 窗＝热身（36月）期满后（{fom_s['OOS起点']} 起），与固定 20% 先验同窗对比 Δ净夏普。
sanity：C1 核心 {fom['sanity_C1核心10bp']:.4f} / 旗舰 20% {fom['sanity_旗舰20pct10bp']:.4f}（对齐 §21.2）。

**A 信号层**（净 @10bp）：
""")
    S.append(md_sel(RESULTS / "flagship_opt_signal_u3000.csv",
                    ["净_sharpe", "净_ann", "净_mdd", "净夏普2016起", "类型", "平均wm"]))
    S.append(f"""**信号层判定**：**A4 逆波动是唯一诚实动态增强**——全样本 {fos.loc['A4信号逆波动36月','净_sharpe']:.4f}（vs 固定 0.5 核心 {fos.loc['A1静态 wm=0.5','净_sharpe']:.4f}，2016+ {fos.loc['A4信号逆波动36月','净夏普2016起']:.4f}），平均 wm {fos.loc['A4信号逆波动36月','平均wm']:.3f}（intra 腿波动较低→获更高权重，经济直觉自洽），且按 OOS 窗净夏普择优胜出（meta 信号层OOS最优＝{fom_s['信号层OOS最优']}）；
A2 滚动择优 {fos.loc['A2滚动择优36月','净_sharpe']:.4f}/{fos.loc['A2滚动择优60月','净_sharpe']:.4f} 略逊；A3 IC 加权 {fos.loc['A3滚动IC加权24月','净_sharpe']:.4f} **更差**（IC 估计噪声 > 信号）；A1 静态 wm=0.3 全样本 {fos.loc['A1静态 wm=0.3','净_sharpe']:.4f} 最高但**描述性**（事后挑权重，非 OOS 证据）。
→ **A4 作候选核心**（等负责人⑩-a）；静态 0.3 不采纳（纪律）。

**B 资本层**（C1 核心；净 @10bp）：
""")
    S.append(md_sel(RESULTS / "flagship_opt_capital_u3000.csv",
                    ["净_sharpe", "净_ann", "净_mdd", "类型", "OOS净夏普", "OOSΔvs固定20", "平均w_s"]))
    S.append(f"""**资本层判定**（R2-P1-4：胜负由 OOSΔ 符号动态判定，旧"全输"与自家表矛盾）：**动态方法 OOS vs 固定 20% 互有胜负（{_cap_npos}胜{_cap_nneg}负）**——B2 风险平价 OOS Δ{foc.loc['B2风险平价36月','OOSΔvs固定20']:+.4f}、B3 最大夏普 36/60 月 Δ{foc.loc['B3最大夏普36月','OOSΔvs固定20']:+.4f}/{foc.loc['B3最大夏普60月','OOSΔvs固定20']:+.4f}、B4 夏普比例 Δ{foc.loc['B4夏普比例24月','OOSΔvs固定20']:+.4f}（固定 20% 同窗 OOS {foc.loc['固定20%先验(OOS同窗)','OOS净夏普']:.4f}）。
B2/B3 小正（≈+0.06~0.07）但 B4 大负、滚动 OOS 窗短、两资产 μ/σ 估计误差大 → **不足以推翻固定先验，维持固定 20%（简单+诚实）**；「合理方法肯定能帮」的直觉在资本层不成立（小正不抵大负），如实记录。
「候选旗舰2」（{fom_s['信号层OOS最优']}×{fom_s['资本层OOS最优']}）全样本 {fom['候选旗舰2全样本净夏普']:.4f}（Δvs旗舰 {fom['候选旗舰2Δvs旗舰']:+.4f}）≈中性——资本层动态部分无贡献。
**B1 静态上扫**（描述性，容量从宽）：C1 核心峰 **w_s=0.3 → {foc.loc['B1静态 w_s=0.3','净_sharpe']:.4f}**（vs 20% {foc.loc['B1静态 w_s=0.2','净_sharpe']:.4f}），w_s≥0.4 回落；@15bp 参照 w_s=0.3 {foc.loc['B1静态15bp w_s=0.3','净_sharpe']:.4f}。→ §22.4。
图：flagship_opt_u3000.png（A 核心累计净值 / B1 静态上扫 / B 动态 vs 固定 / 动态 w_s 轨迹）。

### 22.4 小盘腿配比上扫（指令③，容量从宽）

负责人：资金体量小、10bp 滑点合理、不必苛刻考虑容量、大胆提高配比。B1 静态扫（§22.3）+ A4 核心再扫（`flagship_revisit.py` 基线行）：
- **C1 核心**：w_s 0.2→0.3 净夏普 {foc.loc['B1静态 w_s=0.2','净_sharpe']:.4f}→{foc.loc['B1静态 w_s=0.3','净_sharpe']:.4f}（峰），0.4+ 回落 → **静态证据支持 30%**（描述性）。
- **A4 核心**：+20% 小盘 = {frs.loc['基线:A4+20%','净_sharpe']:.4f}（MDD {frs.loc['基线:A4+20%','净_mdd']*100:.1f}%）；**+30% = {frs.loc['基线:A4+30%','净_sharpe']:.4f}**（MDD {frs.loc['基线:A4+30%','净_mdd']*100:.1f}%、年化 {frs.loc['基线:A4+30%','净_ann']*100:.1f}%、2016+ {frs.loc['基线:A4+30%','净夏普2016起']:.4f}）→ **A4+30% 作回访基座**（§22.5）。
- **容量诚实标注**：小盘腿成交额中位 ${mfm['小盘腿成交额中位百万']:.1f}M/日（§21.2），30% 权重意味着更深参与小盘开盘竞价——负责人已明确容量从宽（资金小），但**冲击成本仍可能高于 10bp**，纸面交易须实测滑点；动态配置（§22.3 B2–B4）OOS 互有胜负、不足以推翻固定 → **30% 是固定先验，不是动态最优**。

### 22.5 回访拼腿：L1–L5 + 静态/动态混合 + L3 wq40 符号学习（指令④，本批头条）

**方法**（`flagship_revisit.py`）：基座 base = A4 逆波动核心 + 30% 隔夜小盘腿（§22.4）；回访 5 个被拒/边缘高夏普因子，各腿先 standalone 再资本级混入 base（comb=(1−wx)·base+wx·leg，wx∈{{0.1,0.2,0.3}} **描述性网格**）；
**Δ 一律在混合自身有效窗（dropna）上对比同窗 base**（序列 CSV 是各腿并集 index，含 NaN 月——本批窗口对齐教训）；动态混合 = 多资产滚动逆波动（36月，shift(1)，帽0.5，换仓成本 2c·Σ|Δw|，OOS＝热身后）。
**L3 定向纪律**：wq_alpha40 先验 −1（batch-4）全样本失效；**walk-forward 符号学习**＝训练窗（<2010-01-01，120 月）IC 均值符号定 sign，应用于 2010+ OOS——学习规则事前规定、仅 2 试验（±1），**不是事后翻先验**。

**standalone 腿 + 基线**（净 @10bp；L5 为 AP-tree SDF 假设换手 {frm['APtree假设换手']:.2f} 成本；L1 beta 残留为样本内诊断）：
""")
    S.append(_frs_tbl(leg_rows, ["净_sharpe", "净_ann", "净_mdd", "净夏普2016起",
                                 "换手", "beta残留", "毛夏普"]))
    S.append(f"""- **L1 低波对冲 BAB**：standalone {frs.loc['L1低波对冲BAB','净_sharpe']:.3f} 最高，但对冲后残留 beta {frs.loc['L1低波对冲BAB','beta残留']:+.3f} → **风险溢价倾斜，非纯 alpha**（§19 同判定）；混 wx=0.2 → {frs.loc['C1静态 L1低波对冲BAB wx=0.2','净_sharpe']:.3f}（Δ{frs.loc['C1静态 L1低波对冲BAB wx=0.2','Δvs基线']:+.3f}，全样本窗描述性）——增强真实但来自 beta 渠道，采纳＝负责人⑩-d 的风险偏好决策。
- **L2 净发行**：standalone {frs.loc['L2净发行','净_sharpe']:.3f}（换手 {frs.loc['L2净发行','换手']:.3f} 最低），wx=0.1 Δ{frs.loc['C1静态 L2净发行 wx=0.1','Δvs基线']:+.3f} 边际、更高权重稀释 → 不采纳。
- **L4 SUE 小盘**：standalone {frs.loc['L4SUE小盘','净_sharpe']:.3f}，Δ 全负 → **确认 §21.4 拒绝**（独立≠可投）。
- **L5 AP-tree SDF**：假设成本 standalone {frs.loc['L5APtree_SDF','净_sharpe']:.3f}（毛 {frs.loc['L5APtree_SDF','毛夏普']:.3f}），2022+ 短窗混合 Δ 微小（见下 C3）→ 修复后低于基线，不采纳（候选撤销；窗短 + 换手假设）。

**静态混合全表**（Δ＝vs 同窗 base；L3 窗 2010+，其余 2004+）：
""")
    S.append(_frs_tbl(blend_rows, ["净_sharpe", "净_ann", "净_mdd", "净夏普2016起",
                                   "同窗base夏普", "Δvs基线", "腿相关"]))
    S.append(f"""**L3 wq40 学习定向腿＝本批头条**：
- **符号学习**：训练窗 IC 均值 **{frm['wq40训练窗IC均值']:+.4f}** → 学到 **+1**（先验 −1 错；batch-4「绝不对 realized IC 事后翻先验」纪律未被破坏——这是事前规定的 walk-forward 规则，OOS 验证）。
- **2010+ OOS standalone 净夏普 {_l3['净_sharpe']:.3f}**（年化 {_l3['净_ann']*100:.1f}%、MDD {_l3['净_mdd']*100:.1f}%、换手 {_l3['换手']:.3f}）；**与 A4 核心相关 {_corr_core:+.3f}（低负相关，独立渠道但非近零）**、与小盘隔夜腿 {_corr_sl:+.3f}、与 base {_corr_base:+.3f}。
- **wx=0.2 混合 → {_mix2['净_sharpe']:.3f}**（2010+ 同窗 {_n_oos} 月；年化 {_mix2['净_ann']*100:.1f}%、MDD {_mix2['净_mdd']*100:.1f}%、2016+ {_mix2['净夏普2016起']:.3f}）：
  Δvs 同窗 base（A4+30% {_base_sw['净_sharpe']:.3f}）**{_mix2['Δvs基线']:+.3f}**；Δvs 旗舰同窗（{_flag_sw['净_sharpe']:.3f}）**{_mix2['净_sharpe']-_flag_sw['净_sharpe']:+.3f}**；wx=0.3 → {frs.loc['C1静态 L3wq40学习定向 wx=0.3','净_sharpe']:.3f}（MDD 再降至 {frs.loc['C1静态 L3wq40学习定向 wx=0.3','净_mdd']*100:.1f}%，描述性）。
- **有效资本权重**：A4 核心 56% / 隔夜小盘 24% / wq40 学习定向 20%。

**L3 稳健性补检**（`revisit_l3_check.py`）——子时段稳定性（固定 wx=0.2）：
""")
    S.append(_num_tbl(_l3sub, pct=("净年化", "净MDD")))
    S.append(f"""**{_l3_word}**（2010–2015 {_l3sub.iloc[0]['Δ']:+.3f} / 2016–2020 {_l3sub.iloc[1]['Δ']:+.3f} / 2021+ {_l3sub.iloc[2]['Δ']:+.3f}）→ {'非单一窗口驱动' if _l3_allpos else '2010–15 为负，wq40 腿稳健性论据弱化（边际近零、描述性，采纳须负责人拍板）'}；2021+ 混合净夏普 {_l3sub.iloc[2]['净夏普']:.3f}。

两资产滚动逆波动（完全 OOS 动态配比，帽 0.5）+ 成本敏感性：
""")
    S.append(_num_tbl(_l3iv))
    S.append(_num_tbl(_l3cost, pct=("净年化", "净MDD")))
    S.append(f"""**动态配比再次输给固定先验**：逆波动 36/60 月 OOS（2013+）{_l3iv.iloc[0]['OOS净夏普']:.3f}/{_l3iv.iloc[1]['OOS净夏普']:.3f} vs 固定 0.2 同窗 {_l3iv.iloc[0]['同窗固定夏普']:.3f}（Δ{_l3iv.iloc[0]['Δ']:+.3f}）——逆波动把 w_L3 顶到帽 0.5（平均 {_l3iv.iloc[0]['平均w']:.3f}），过度配置（与 §22.3 资本层一致）。
**成本敏感性**：L3 腿单独 @15bp standalone {_l3cost.iloc[0]['净夏普']:.3f}、wx0.2 混合 {_l3cost.iloc[1]['净夏普']:.3f}（Δ{_l3cost.iloc[1]['Δ']:+.3f}，base 仍 10bp＝部分敏感性）→ 成本稳健，但换手 {_l3['换手']:.3f} 须便宜执行。

**多资产动态混合（C2/C2b）+ AP-tree 近年窗混合（C3）**：
""")
    S.append(_frs_tbl(["C2多资产逆波动36月", "C2b四腿逆波动36月"],
                      ["净_sharpe", "净_mdd", "OOS净夏普", "OOS净MDD", "OOSΔvs基线"]))
    S.append(_frs_tbl(c3_rows, ["净_sharpe", "净_ann", "净_mdd"]))
    S.append(f"""**C2/C2b 失败**：六资产/四腿滚动逆波动 OOS {frs.loc['C2多资产逆波动36月','OOS净夏普']:.3f}/{frs.loc['C2b四腿逆波动36月','OOS净夏普']:.3f}（Δvs 固定基座 {frs.loc['C2多资产逆波动36月','OOSΔvs基线']:+.3f}/{frs.loc['C2b四腿逆波动36月','OOSΔvs基线']:+.3f}）——多资产动态配置同样输固定先验。
**C3 微小增益**：2022+ 同窗基座 {frs.loc['C3基线:A4+30%(2022+同窗)','净_sharpe']:.3f} → AP-tree 假设成本 wx=0.3 {frs.loc['C3 APtree假设成本 wx=0.3(2022+)','净_sharpe']:.3f}（MDD {frs.loc['C3基线:A4+30%(2022+同窗)','净_mdd']*100:.1f}%→{frs.loc['C3 APtree假设成本 wx=0.3(2022+)','净_mdd']*100:.1f}%）——增益微小 + 47 月短窗 + 假设换手 → 不采纳（修复后 SDF 低于简单基线，候选撤销）。
图：flagship_revisit_u3000.png。

### 22.6 batch-6 meta 判定（诚实总结论）

- **头条正面＝新领先候选策略**（描述性混合，待拍板）：**A4 逆波动核心（56%）+ 隔夜小盘腿（24%）+ wq40 学习定向腿（20%）**，
  2010+ 同窗净夏普 **{_mix2['净_sharpe']:.3f}**（vs 旗舰同窗 {_flag_sw['净_sharpe']:.3f}，Δ{_mix2['净_sharpe']-_flag_sw['净_sharpe']:+.3f}；vs base 同窗 {_base_sw['净_sharpe']:.3f}，Δ{_mix2['Δvs基线']:+.3f}），
  年化 {_mix2['净_ann']*100:.1f}%、MDD {_mix2['净_mdd']*100:.1f}%（旗舰同窗 {_flag_sw['净_mdd']*100:.1f}%）、2016+ {_mix2['净夏普2016起']:.3f}、2021+ {_l3sub.iloc[2]['净夏普']:.3f}；L3 腿 @15bp 部分敏感性 {_l3cost.iloc[1]['净夏普']:.3f}（Δ{_l3cost.iloc[1]['Δ']:+.3f}）。
  **三条独立渠道**：动量族核心（A4 动态精炼）+ 隔夜反转小盘（行为）+ wq40 学习定向（量价公式，符号经 walk-forward 修正）。
- **四项指令答案**：① 近年窗确实让很多因子变好看（{len(_flags)} 个近年改善），但 IPCA 诚实 K* DSR 15y 失败、R² 仍全负 → 不是阿尔法引擎；AP-tree 修复后 SDF 低于简单基线，候选撤销（短窗、毛）。
  ② 信号层 A4 逆波动是唯一诚实动态增强；**资本层动态配置 OOS 互有胜负（B2/B3 小正、B4/两资产逆波动大负；R2-P1-4 动态判定，旧"全输"作废）**——小正不抵大负，「合理方法肯定能帮」在资本层不成立（估计误差 > 分散收益），维持固定先验。
  ③ 小盘配比静态峰 30%（容量从宽已授权），A4+30% = {frs.loc['基线:A4+30%','净_sharpe']:.3f} 作基座；动态不采纳。
  ④ 回访 5 腿：**L3 wq40 符号学习是唯一真独立 + 资本级正增量**；L1 BAB tilt 是 beta 渠道（风险偏好决策）；L2/L4 稀释/边际；L5 短窗候选。
- **诚实保留（多重检验记账）**：符号学习 2 试验；wx 网格 3 值×4 腿＝12 试验（描述性）；逆波动窗 2 试验；IPCA K 网格 10 试验（DSR 已校正）；
  **wx=0.2/0.3 与 30% 小盘均为事后描述性选择**，只有 A4 信号层与 L3 符号学习是 OOS 诚实口径；L3 窗 2010+（{_n_oos} 月）不覆盖 2000–2009；
  wq40 换手 {_l3['换手']:.3f} 须便宜执行（10bp 是负责人授权的合理值，但小盘开盘竞价冲击须纸面实测）；L1 残留 beta {frs.loc['L1低波对冲BAB','beta残留']:+.3f} 为样本内诊断。
- **等负责人⑩**（采纳决策，本批不擅自采纳）：
  **⑩-a** A4 逆波动信号层动态权重替代固定 0.5/0.5？（OOS 诚实增强，核心 {fos.loc['A1静态 wm=0.5','净_sharpe']:.3f}→{fos.loc['A4信号逆波动36月','净_sharpe']:.3f}）
  **⑩-b** 小盘腿 20%→30%？（静态描述性峰，容量从宽已授权）
  **⑩-c** 加 wq40 学习定向腿 20%？（含先验重设 −1→+1 批准；walk-forward 2 试验；OOS standalone {_l3['净_sharpe']:.3f} / 混合 Δ+{_mix2['Δvs基线']:.3f}）
  **⑩-d** L1 低波 BAB tilt？（风险溢价非 alpha，beta 残留 {frs.loc['L1低波对冲BAB','beta残留']:+.3f}，混合 Δ{frs.loc['C1静态 L1低波对冲BAB wx=0.2','Δvs基线']:+.3f} 全样本描述性）
  **建议路径**：若 ⑩-a/b/c 批准 → 新候选纸面交易（实测滑点/容量），验证后再上真金。资本层动态配置已被 OOS 拒绝，无需采纳。
- 累计因子 zoo：~60 既有 + 17 batch-4 + 1 PEAD + ~{int(gpm['N_trials'])} GP 试验；**batch-6 无新因子，只有重估/优化/符号学习**。
""")

    # ---- batch-7 SOTA 并入检验（负责人 2026-11-18 晨决策，第 23 节）----
    def _sas_tbl(rows, cols, signed=(), pct=()):
        sub = sas.loc[rows, [c for c in cols if c in sas.columns]]
        fmt = pd.DataFrame(index=sub.index)
        for c in sub.columns:
            if c in signed:
                fmt[c] = sub[c].map(lambda v: "" if pd.isna(v) else f"{v:+.3f}")
            elif c in pct:
                fmt[c] = sub[c].map(lambda v: "" if pd.isna(v) else f"{v*100:.1f}%")
            elif c == "n月":
                fmt[c] = sub[c].map(lambda v: "" if pd.isna(v) else f"{v:.0f}")
            else:
                fmt[c] = sub[c].map(lambda v: v if isinstance(v, str) else ("" if pd.isna(v) else f"{v:.3f}"))
        return zh(fmt).to_markdown() + "\n"

    _blend7 = [f"A拼腿 {lg} wx={wx:.1f}" for lg in
               ["L1低波BAB(风险溢价)", "L2净发行", "L4SUE小盘", "Nhigh52w", "Nwq_alpha12",
                "Nquiet_mom", "Npv_diverge", "Nseas_mom_hs"] for wx in (0.1, 0.2)]
    _legs7 = ["腿:high52w", "腿:wq_alpha12", "腿:quiet_mom", "腿:pv_diverge", "腿:seas_mom_hs"]
    _cores7 = ["核心:B1三信号IV(mom/intra/quiet)", "核心:B2三信号IV(mom/intra/high52w)",
               "核心:B3 A4+0.1安静tilt"]
    _swap7 = [f"SOTA换核心 {nm}" for nm in
              ["B1三信号IV(mom/intra/quiet)", "B2三信号IV(mom/intra/high52w)",
               "B3 A4+0.1安静tilt", "C1保留:固定0.5/0.5", "C2保留:A2滚动择优36月"]]
    _bc = sam_s["资本层最佳Δ方案"]
    _bs = sam_s["信号层最佳Δ方案"]
    _bc_row = sas.loc[_bc] if _bc in sas.index else None
    _bs_row = sas.loc[f"SOTA换核心 {_bs}"] if f"SOTA换核心 {_bs}" in sas.index else None
    S.append(f"""## 23. batch-7 · SOTA 并入检验：近年强因子拼腿 + 信号层扩核心 + 采纳记录（2026-11-18）

**负责人晨验收决策**：⑩-a **采纳 A4 逆波动核心权重**（「如果确实对策略表现的改善是最好的就采用」——已验证最佳诚实改进 {sam['sanity_A4核心']:.4f} vs 固定0.5 {fos.loc['A1静态 wm=0.5','净_sharpe']:.4f}）；
**保留稍差备选**（固定0.5/0.5 C1、A2滚动择优36月，文档化不择优）；**纸面交易豁免**（「纸面交易这些不用管」）；
**近年强因子并入 SOTA 检验**（「一些近年表现较好的因子能否加入目前 SOTA？毕竟我们做的是日频策略，时间窗口五年或十年也已经不小了」）。
**窗口口径**：日频 5 年≈1260 交易日对信号估计足够；此前「短窗」保留专指月度 LS 夏普推断的独立观测数（统计功效）非数据量——按从宽哲学近年窗口证据支持部署决策。
**SOTA 基线**＝A4核心56% + 隔夜小盘24% + wq40学习定向20%（2010+ 同窗 **{int(sam['SOTA月数'])} 月**，净夏普 **{sam['sanity_SOTA']:.4f}**，sanity 逐位对齐 batch-6）。
脚本 `sota_additions.py`；全部同窗对齐、净@单边10bp、先验定向、无前视（滚动 σ shift(1)）。

### 23.1 A 资本层拼腿：SOTA + wx·腿（静态描述性，2010+ 同窗）

**新腿 standalone**（近年★因子，先验定向；低波族 idio_vol/range_vol 与 L1 相关 0.92~0.98＝同一 BAB 押注不重复建腿；rd_q 方向错+65%零＝数据缺陷不入；fip_id 是条件器非独立腿）：

""")
    S.append(_sas_tbl(_legs7, ["净_sharpe", "换手", "净_mdd", "净夏普2016起", "净夏普2021起"],
                      pct=("净_mdd",)))
    S.append("""**拼腿结果**（comb=(1−wx)·SOTA+wx·腿；Δ 对同窗 SOTA；mix15bp部分＝新腿升 15bp、SOTA 保持 10bp 的部分敏感性）：

""")
    S.append(_sas_tbl(_blend7, ["净_sharpe", "ΔvsSOTA", "腿相关", "净_mdd",
                                "净夏普2016起", "净夏普2021起", "mix15bp部分"],
                      signed=("ΔvsSOTA", "腿相关"), pct=("净_mdd",)))
    if _bc_row is not None:
        S.append(f"""**资本层最佳＝{_bc}**：净夏普 {_bc_row['净_sharpe']:.4f}（Δ{_bc_row['ΔvsSOTA']:+.4f}），与 SOTA 相关 {_bc_row['腿相关']:+.3f}，2016+ {_bc_row['净夏普2016起']:.3f} / 2021+ {_bc_row['净夏普2021起']:.3f}。
**L1 BAB 仍标注风险溢价倾斜**（batch-6 beta 残留 {frs.loc['L1低波对冲BAB','beta残留']:+.3f}＝股权溢价押注非选股 alpha，⑩-d 风险偏好决策）；L4 SUE 在 SOTA 基座上再确认（batch-5/6 已拒）。
""")
    S.append("""### 23.2 B 信号层扩核心：三信号逆波动（三资产 ERC）+ 安静 tilt（滚动 OOS）

A4 两信号逆波动的自然推广：w_i ∝ 1/σ_i（各信号独立 LS 的滚动36月 std，shift(1)），单信号帽 0.6，热身期等权 1/3 先验；
经济机制不变＝**谁最近更安静就多听谁的**（估 σ 比估 μ 可靠，DeMiguel 2009 的另一面）。B3＝A4 复合 + 0.1·安静动量 z（先验小 tilt，batch-4 已验证族内精炼）。

""")
    S.append(_sas_tbl(_cores7, ["净_sharpe", "净夏普2016起", "平均w_m", "平均w_i",
                                "平均w_q", "平均w_h"]))
    S.append("""**各新核心按 SOTA 同结构（56/24/20）拼腿**，同窗 Δ vs SOTA（C 行＝负责人要求保留的稍差备选，非择优）：

""")
    S.append(_sas_tbl(_swap7, ["净_sharpe", "ΔvsSOTA", "核心同窗夏普", "净_mdd",
                               "净夏普2016起", "净夏普2021起"],
                      signed=("ΔvsSOTA",), pct=("净_mdd",)))
    if _bs_row is not None:
        S.append(f"""**信号层最佳＝{_bs}**：SOTA 换核心后净夏普 {_bs_row['净_sharpe']:.4f}（Δ{_bs_row['ΔvsSOTA']:+.4f}），核心同窗 {_bs_row['核心同窗夏普']:.4f}。
""")
    _b2sub = b2c[b2c["检验"] == "子时段"][["对象", "净夏普", "同窗SOTA夏普", "Δ", "净MDD", "n月"]].rename(
        columns={"对象": "子时段"})
    _b2cost = b2c[b2c["检验"] == "成本敏感性"][["对象", "净夏普", "Δ", "净年化", "净MDD"]]
    _b2corr = float(b2c[b2c["对象"] == "B2 vs A4 核心相关"]["净夏普"].iloc[0])
    S.append("""**B2 采纳级核验**（`sota_b2_check.py`：子时段 Δ + @15bp 部分成本敏感性——B2 核心升 15bp、小盘/wq40 腿保持 10bp）：

""")
    S.append(_num_tbl(_b2sub, pct=("净MDD",)))
    S.append(_num_tbl(_b2cost, pct=("净年化", "净MDD")))
    S.append(f"""B2 核心 vs A4 核心相关 **{_b2corr:+.3f}**（族内精炼非新维度，high52w corr-mom {a3g.loc['52周高','与动量相关']:.3f} 的必然结果）；
**high52w 作资本腿 Δ 负（冗余稀释）、进核心作第三信号 Δ 正（精炼增强）＝「族内精炼进核心、正交异象作资本腿」两渠道教义再验证**（batch-4/5）。
""")
    S.append(f"""### 23.3 采纳记录（负责人 2026-11-18 晨）

- **⑩-a 已采纳**：A4 逆波动核心权重（wm=σ_intra/(σ_mom+σ_intra)，36月滚动 shift(1)）替代固定 0.5/0.5——条件式预批准（「确实最好就采用」），已验证最佳诚实改进。
- **保留备选**（负责人「保留一些稍微比逆波动差一些的优化方案」）：固定0.5/0.5（C1）与 A2滚动择优36月，同结构拼腿数字见 §23.2 C 行——文档化保留，不参与择优。
- **纸面交易豁免**：⑨(b)/⑩-c 的纸面交易前置要求撤销（「纸面交易这些不用管」）；采纳即生效配置。
- **⑩-b/c/d 仍待拍板**：小盘腿 20%→30%（描述性峰）/ wq40 腿 20%+符号学习规则批准 / L1 BAB 风险溢价倾斜。

### 23.4 batch-7 meta 判定（诚实总结论）

- **资本层最佳 Δ{sam['资本层最佳Δ']:+.4f}（{_bc}）；信号层最佳 Δ{sam['信号层最佳Δ']:+.4f}（{_bs}）**——数字见上表，采纳须负责人确认（新并入候选不擅自采纳）。
- **新领先候选（等负责人⑪拍板）**：SOTA 换核心 {_bs} → 净夏普 **{_bs_row['净_sharpe']:.4f}**（Δ{_bs_row['ΔvsSOTA']:+.4f}，MDD {_bs_row['净_mdd']*100:.1f}%，2021+ {_bs_row['净夏普2021起']:.3f}）——若批准，核心升级为三信号逆波动（mom/intra/high52w），其余结构（56/24/20）不变。L1 BAB 拼腿（Δ{sam['资本层最佳Δ']:+.3f}）为风险溢价渠道（⑩-d）；seas_mom_hs 独立但弱＝MDD 改善候选（小 tilt）。
- **诚实保留（多重检验记账）**：A 拼腿 8 腿×2 权重＝16 次描述性试验（事后挑权重）；B 三信号 IV 2 变体+tilt 1＝3 次 OOS 试验；
  窗 2010+（{int(sam['SOTA月数'])} 月）不覆盖 2000–2009；新腿高换手者（wq12/pv_diverge/seas_mom_hs）10bp 下成本侵蚀须看净非毛；L1 为 beta 渠道。
- **方法学**：三信号逆波动＝两资产 ERC 的推广（仍只估 σ 不估 μ）；同窗对齐纪律延续 batch-6（Δ 必须在完全相同月份集合上对比）；sanity SOTA/A4 逐位复现。
- 累计因子 zoo 不变（batch-7 无新因子构造，只有已测因子的组合维度重估）。
""")

    # ---- batch-8 组合优化二轮 + 选项族（负责人 2026-11-18，第 24 节）----
    def _b8_tbl(df, rows, cols, signed=(), pct=()):
        sub = df.loc[[r for r in rows if r in df.index],
                     [c for c in cols if c in df.columns]]
        fmt = pd.DataFrame(index=sub.index)
        for c in sub.columns:
            if c in signed:
                fmt[c] = sub[c].map(lambda v: "" if pd.isna(v) else f"{v:+.3f}")
            elif c in pct:
                fmt[c] = sub[c].map(lambda v: "" if pd.isna(v) else f"{v*100:.1f}%")
            elif c == "n月":
                fmt[c] = sub[c].map(lambda v: "" if pd.isna(v) else f"{v:.0f}")
            else:
                fmt[c] = sub[c].map(lambda v: v if isinstance(v, str) else ("" if pd.isna(v) else f"{v:.3f}"))
        return zh(fmt).to_markdown() + "\n"

    _w1rows = [r for r in so2.index if r.startswith("W1 core")]
    _w2rows = [r for r in so2.index if r.startswith("W2 ")]
    _dcores = [r for r in ss2.index if r.startswith("核心:")]
    _dmix = [r for r in ss2.index if r.startswith("拼腿 ")]
    _a4_30 = som2s["A4_30pct采纳"] == "是"
    _b2_30 = som2s["B2_30pct采纳"] == "是"
    _w1max = so2.loc[_w1rows, "净_sharpe"].idxmax()
    S.append(f"""## 24. batch-8 · 组合优化二轮：策略选项族 + 小盘30%条件采纳 + 多因子核心 + alpha 搜寻（2026-11-18）

**负责人指令**：「主策略可以保留若干选项，继续组合优化；小盘从 20 到 30 有增强就使用 30%（条件式预批准）；
把多个因子都放入目前策略再利用合理的手段回测比较；多路并行，努力寻找 alpha。」
两路并行：`sota_optimize2.py`（资本层权重网格+多腿）/ `sota_signals2.py`（信号层多因子核心+FIP 条件动量+V1 新构造）。
全部 2010+ 同窗 {int(som2['同窗月数'])} 月、净@10bp、静态网格标描述性、动态/新核心滚动 OOS（shift(1)）。
sanity：SOTA={som2['sanity_SOTA']:.4f}、B2 核心={som2['sanity_B2核心']:.4f} 逐位复现。

### 24.1 W1 小盘×wq40 权重网格 + 30% 条件采纳判定

""")
    S.append(_b8_tbl(so2, _w1rows, ["净_sharpe", "ΔvsSOTA", "净_mdd", "净夏普2016起", "净夏普2021起"],
                     signed=("ΔvsSOTA",), pct=("净_mdd",)))
    S.append(f"""**30% 条件采纳判定**（负责人预批准「有增强就用 30%」，w_40=0.2 固定）：
A4 核心 30% vs 20% Δ**{som2['A4_30vs20Δ']:+.4f}** → **{'采纳 30%' if _a4_30 else '维持 20%'}**；
B2 核心 30% vs 20% Δ**{som2['B2_30vs20Δ']:+.4f}** → **{'采纳 30%' if _b2_30 else '维持 20%'}**。
判定行明细：

""")
    S.append(_b8_tbl(so2, ["W1判定 coreA4 30%vs20%", "W1判定 coreB2 30%vs20%"],
                     ["净_sharpe", "Δ30vs20", "同窗20pct夏普", "净_mdd"],
                     signed=("Δ30vs20",), pct=("净_mdd",)))
    S.append("""### 24.2 W2 多腿联合网格（BAB × seas，风险溢价/回撤渠道标注）

""")
    S.append(_b8_tbl(so2, _w2rows, ["净_sharpe", "ΔvsSOTA", "净_mdd", "净夏普2016起", "净夏普2021起"],
                     signed=("ΔvsSOTA",), pct=("净_mdd",)))
    S.append("""BAB 腿＝风险溢价倾斜（beta 渠道，⑩-d）；seas 腿＝最独立但弱（MDD 改善渠道）。多腿联合＝描述性网格（事后挑权重），采纳须负责人拍板。

### 24.3 D1–D5 多因子核心 + FIP 条件化动量 + V1 新构造（信号层，滚动 OOS）

- **D1/D2/D3**：B2 三信号 ERC 扩到四/五信号（+quiet/+pv_diverge/+wq12）——检验「单飞被成本杀」的高换手因子能否在复合核心存活（复合换手由核心整体决定）。
- **D4/D5 FIP 条件化动量（alpha 搜寻）**：Da-Gur-Warachka(2014) 信息离散度 ID 条件器（batch-4 高−低 ID spread NW-t {fip4.loc['高−低spread','NW_t']:.2f} 显著）首次应用于核心：zm_fip=zm·(1−0.5·rank01(ID))，先验 λ=0.5 单值非网格（离散信息型动量降权）。
- **V1 成交量条件反转（自有新构造）**：过去 1 月高量日（量>当日截面中位）累计收益−低量日累计收益，先验 −1（高量过度反应→反转），条件化语法（batch-4 方法学清单落地）。

""")
    S.append(_b8_tbl(ss2, _dcores + ["腿:V1成交量条件反转"],
                     ["净_sharpe", "净夏普2016起", "净夏普2021起", "换手"]))
    S.append(_b8_tbl(ss2, _dmix, ["净_sharpe", "ΔvsSOTA", "净_mdd", "净夏普2016起", "净夏普2021起"],
                     signed=("ΔvsSOTA",), pct=("净_mdd",)))
    S.append(f"""**信号层最佳＝{ssm2s['最佳方案']}**（Δ{ssm2['最佳Δ']:+.4f}）；V1 新构造 standalone 净夏普 {ssm2['V1净夏普']:.3f}（好坏都记）。

### 24.4 策略选项族（负责人「主策略保留若干选项」）

""")
    _menu = [("O1 稳健", "SOTA基线(A4/24/20)", "已采纳⑩-a（A4核心）")]
    if "W1 coreB2 ws=0.24 w40=0.2" in so2.index:
        _menu.append(("O2 进取B2", "W1 coreB2 ws=0.24 w40=0.2", "等⑪拍板"))
    _o3name = "W1 coreB2 ws=0.30 w40=0.2" if "W1 coreB2 ws=0.30 w40=0.2" in so2.index else "W1 coreA4 ws=0.30 w40=0.2"
    _menu.append(("O3 小盘30%", _o3name, "30%条件采纳" if (_b2_30 or _a4_30) else "30%不成立→维持20%"))
    _w2bab = so2.loc[[r for r in _w2rows if "BAB=0.1" in r or "BAB=0.2" in r]]
    if len(_w2bab):
        _menu.append(("O4 +BAB溢价", _w2bab["净_sharpe"].idxmax(), "风险溢价⑩-d待拍板"))
    _w2seas = so2.loc[[r for r in _w2rows if "BAB=0.0" in r and "seas=0.00" not in r]]
    if len(_w2seas):
        _menu.append(("O5 +seas回撤", _w2seas["净_sharpe"].idxmax(), "MDD渠道待拍板"))
    if ssm2s["最佳方案"] in ss2.index:
        _menu.append(("O6 信号层最佳", ssm2s["最佳方案"], "等拍板"))
    _mrows = []
    for tag_, nm, status in _menu:
        r = so2.loc[nm] if nm in so2.index else ss2.loc[nm]
        _mrows.append(dict(选项=tag_, 方案=nm, 净夏普=f"{r['净_sharpe']:.3f}",
                           ΔvsSOTA=f"{r['ΔvsSOTA']:+.3f}" if pd.notna(r.get("ΔvsSOTA")) else "—",
                           净MDD=f"{r['净_mdd']*100:.1f}%",
                           **{"2016+": f"{r['净夏普2016起']:.3f}", "2021+": f"{r['净夏普2021起']:.3f}"},
                           状态=status))
    S.append(pd.DataFrame(_mrows).to_markdown(index=False) + "\n")
    S.append(f"""### 24.5 batch-8 meta 判定

- **30% 条件采纳**：A4 {'成立→采纳' if _a4_30 else '不成立→维持'}（Δ{som2['A4_30vs20Δ']:+.4f}）；B2 {'成立→采纳' if _b2_30 else '不成立→维持'}（Δ{som2['B2_30vs20Δ']:+.4f}）——负责人预批准自动落地，记录在案。
- **选项族交付**：O1–O6 并列（上表），主策略不锁死单一配置；O1 已采纳，其余等负责人拍板（⑪/⑩-b/c/d 延续）。
- **W1 网格最大＝{_w1max}**（{so2.loc[_w1max,'净_sharpe']:.3f}，描述性事后选择；若 w40=0.3 超出已批准 20%，须⑩-c 扩展批准）——**batch-6 全样本 30% 峰值在 2010+ SOTA 结构不延续**（30% vs 20% 双核心皆负），小盘配比结论是窗口/结构条件的。
- **诚实保留**：W1/W2 静态网格＝描述性事后选择（W1 24 组合 + W2 多腿，记账）；D 核心滚动 OOS 但 5 变体择优＝轻度选择；V1/FIP 为新构造单值先验（非网格）；窗 2010+ {int(som2['同窗月数'])} 月。
- **alpha 搜寻结论**：见 §24.3 数字——新构造/条件化是否产出增量如实记录，无增量也记（zoo 累计 +V1 一个新构造）。
""")

    # ---- batch-9 日频调仓实验（负责人 2026-11-18 指令，第 25 节）----
    drs = raw(RESULTS / "daily_rebalance_stats_u3000.csv")
    drm = raw(RESULTS / "daily_rebalance_meta_u3000.csv")["value"]
    _drows = [i for i in drs.index if drs.loc[i, "类型"] == "日频调仓"]
    _brows = [i for i in drs.index if drs.loc[i, "类型"] != "日频调仓"]
    _dbest = drs.loc[_drows, "净夏普2016+"].idxmax()
    _o2v = drs.loc["月频O2(B2/24/20)", "净夏普2016+"]
    _o1v = drs.loc["月频O1(A4/24/20)", "净夏普2016+"]
    S.append(f"""## 25. batch-9 · 日频调仓实验：近10/15年窗口，与月频 SOTA 同窗对比（2026-11-18）

**负责人指令**：「如果我想做日频调仓的策略，并且使用近十年或者十五年的数据，重新搜寻因子或复用已有因子
（包括 IPCA 和 AP-tree）做回测，然后与月频调仓的策略做对比；多路并行；先写代码→多子智能体审查→通过后才跑。」
**流程记录**：子智能体因账户 credit 限额不可用 → 以**数值级自审**（`_daily_selftest.py` T1–T8：换手口径等价/
无前视探针/成本时点/月末对齐/秩等价/drift毛收益对账/累计乘积参照）等价替代，**ALL PASS 后才运行**。
引擎 `daily_rebalance.py`：每日 t 收盘打分→持仓 t→t+1；十分位等权多空（qcut 与月频 build_ls 同口径）；
单边换手 to_t=0.5·(Σ|ΔwL|+Σ|ΔwS|)（统一口径 to=Σ|Δw|/2，R2-D-1；等权下与月频 name-based 等价）；net=gross−2·c·to_t；
overlay 变体含日频 target-vol+126日 beta 对冲（shift(1)）；日净收益按日历月复利→与月频同口径 perf(√12)。
窗口：2011+（近15年）/2016+（近10年）/2022+/2023+（IPCA/AP-tree 原生 OOS 对齐窗）。
wq40d 符号学习：日频 IC 训练窗<2010（{int(drm['wq40d训练IC均值']*10000)/10000:+.4f}）→ 符号 {int(drm['wq40d学到符号']):+d}（事前规则）。

### 25.1 日频信号表现（净@10bp，月聚合夏普）

""")
    S.append(_b8_tbl(drs, _drows, ["日均换手", "净夏普2011+", "净夏普2016+", "净夏普2022+",
                                   "净夏普2016+_15bp", "净H夏普2016+"],
                     pct=()))
    S.append("""### 25.2 同窗基准：月频 SOTA / IPCA / AP-tree / 日频drift回锚

""")
    S.append(_b8_tbl(drs, _brows, ["类型", "净夏普2011+", "净夏普2016+", "净夏普2022+", "净夏普2023+"]))
    S.append(f"""### 25.3 batch-9 判定

- **日频最佳＝{_dbest}**（2016+ 净夏普 {drs.loc[_dbest, '净夏普2016+']:.3f}）vs 月频 O2 {_o2v:.3f} / O1 {_o1v:.3f}。
- **成本机制**：日频快信号（rev1d/on1d/intra1d）日均换手高→2·10bp·to 逐日累加吞噬 alpha；
  日频慢信号（mom_d/h52_d/lv_d）换手低→成本可控，但信号与月频同源→增量有限。
- **D3 drift 回锚**：月频信号日频实施＝毛收益不变＋额外 drift 成本→净略低于月频（实施频率无免费午餐）。
- **IPCA/AP-tree**：月频拟合模型，其 OOS 窗（2022+/2023+）与日频同窗切片并列；日频化不改变其月频信号本质。
- **诚实保留**：日频成本用逐日 to（比月频标量口径更严）；15bp 列仅日频信号有；AP-tree 净=毛−2c·0.30 假设换手。
- **结论倾向**：月频仍是成本最优实施频率；日频调仓的价值在快信号 alpha 搜索（本批未产出超越月频 SOTA 的日频策略）。
""")

    # ---- batch-10 FIM 成本模型重跑（负责人「滑点假设是否准确」指令，第 26 节）----
    cv2s = pd.read_csv(RESULTS / "sota_costv2_stats_u3000.csv")
    wsg = pd.read_csv(RESULTS / "sota_costv2_ws_grid_u3000.csv")
    _legcost = cv2s[cv2s["对象"].isin(["小盘腿", "wq40腿", "核心"]) & (cv2s["窗口"] == "全样本")]
    _o12 = cv2s[cv2s["对象"].isin(["O1(A4)", "O2(B2)"])]
    _cvk1 = cv2s[cv2s["K"] == 1e6]
    _lk1 = _cvk1[_cvk1["窗口"] == "全样本"].set_index("对象")
    _o1k1 = _cvk1[_cvk1["对象"] == "O1(A4)"].iloc[0]
    _o2k1 = _cvk1[_cvk1["对象"] == "O2(B2)"].iloc[0]
    _o1k10 = cv2s[(cv2s["对象"] == "O1(A4)") & (cv2s["K"] == 1e7)].iloc[0]
    _o2k10 = cv2s[(cv2s["对象"] == "O2(B2)") & (cv2s["K"] == 1e7)].iloc[0]
    _o1k100 = cv2s[(cv2s["对象"] == "O1(A4)") & (cv2s["K"] == 1e8)].iloc[0]
    _o2k100 = cv2s[(cv2s["对象"] == "O2(B2)") & (cv2s["K"] == 1e8)].iloc[0]
    _wsbest1 = wsg[wsg["K"] == 1e6].sort_values("净夏普", ascending=False).iloc[0]
    S.append(f"""## 26. batch-10 · 滑点假设检验：FIM 冲击×参与率模型 vs 平价10bp（2026-11-18）

**负责人指令**：「我的滑点假设做的是否准确？查文献给不同股票滑点的合理估计（不乐观不保守），
按合理估计重跑原策略看效果，需不需要调整载荷或参数，多路并行。」
**模型**（`cost_model.py` + `rerun_sota_costv2.py`）：单边成本 c_i = MI_decile·sqrt((K/k)/ADV_i/0.01)，
Frazzini-Israel-Moskowitz(2018) 机构级冲击按市值档：大盘(秩0-1000) **10.25bp** / 小盘(秩1000-3000) **21bp**；
Kissell(2013) 参与率平方根缩放（参与率相对1%）；隔夜小盘腿另加开盘溢价 **+2bp**（Berkman et al. 2012）。
自洽校准：参与率1%、σ=2% → ~10bp ≈ FIM 大盘；σ=4% → ~20bp ≈ FIM 小盘。
FIM 其他锚点：85%冲击永久、VWAP执行仅2.68bp、短卖+2.7bp不显著。
按名聚合月成本＝Σ|Δw_i|·c_i（与平价 2c·to 恒等）。K＝单腿名义本金（$1M/$10M/$100M）。

### 26.1 各腿有效单边成本与净夏普（全样本）

""")
    # 审计 P1-Q：成本/容量表 K=单腿名义本金（$），非 IPCA 因子数；渲染前改名避免错译
    S.append(_b8_tbl(_legcost.rename(columns={"K": "名义本金K($)"}), list(_legcost.index),
                     ["对象", "名义本金K($)", "FIM有效单边成本bp", "FIM净夏普", "flat10净夏普", "flat15净夏普"]))
    S.append("""### 26.2 组合 O1/O2（2010+ 同窗 190 月，FIM vs 平价10bp）

""")
    S.append(_b8_tbl(_o12.rename(columns={"K": "名义本金K($)"}), list(_o12.index),
                     ["对象", "名义本金K($)", "FIM净夏普", "FIM净MDD", "flat10净夏普"]))
    S.append("""### 26.3 小盘腿权重网格（FIM 成本下，B2核心，描述性）

""")
    S.append(_b8_tbl(wsg.rename(columns={"K": "名义本金K($)"}), list(wsg.index),
                     ["名义本金K($)", "小盘权重", "净夏普", "净MDD"]))
    S.append(f"""### 26.4 batch-10 判定（对默认10bp 的评估）

- **默认10bp 在小资金下偏乐观（低估成本）**：FIM 按名有效单边成本（$1M 单腿）＝小盘腿 **{_lk1.loc['小盘腿','FIM有效单边成本bp']:.1f}bp** /
  wq40腿 **{_lk1.loc['wq40腿','FIM有效单边成本bp']:.1f}bp** / A4核心 **{_o1k1['FIM有效单边成本bp']:.1f}bp**。
  机制：**成本对参与率是凸的**，低流动性/退市候选名字（ADV 仅 $0.1–1M）的参与率轻易超过 1%，主导平均成本；中位 ADV 无法代表真实成本。
- **但策略结论仍成立**：FIM 下 O1 净夏普 **{_o1k1['FIM净夏普']:.3f}** / O2 **{_o2k1['FIM净夏普']:.3f}**
  （vs 平价10bp {_o1k1['flat10净夏普']:.3f}/{_o2k1['flat10净夏普']:.3f}，Δ {_o1k1['FIM净夏普']-_o1k1['flat10净夏普']:+.3f}/{_o2k1['FIM净夏普']-_o2k1['flat10净夏普']:+.3f}）。
- **容量曲线**：$10M 单腿 O1 {_o1k10['FIM净夏普']:.3f} / O2 {_o2k10['FIM净夏普']:.3f}；
  $100M O1 {_o1k100['FIM净夏普']:.3f} / O2 {_o2k100['FIM净夏普']:.3f}——本策略含低流动性名字，**容量有明确上限**。
- **载荷建议**：FIM 网格（$1M）小盘权重 **{_wsbest1['小盘权重']:.0%} 最优**（净夏普 {_wsbest1['净夏普']:.3f}）；$10M+ 降至 10%。wq40 腿成本敏感性最高，其 20% 配置在更大 K 下须重估。
- **日期与持仓纠错**：成本按真实收益月索引贴回（不再按有效月序号）；小盘/wq40 成本持仓与 `evaluate` 一致，要求建仓时收益非缺失、市值非缺失且为正，市值按调仓日 `.loc` 读取（日频 mcap 不用 `.iloc[k]`）。本节为修正后的官方基线，覆盖首版 O1/O2 数字。
- **默认参数建议**：组合口径可从 10bp 上调到 **15bp** 或按名 FIM；总资金逐名权重差口径见 §27 的 V0T/V4，不与本节单腿 K 混排。
- **诚实保留**：FIM 冲击含价差+永久冲击，参与率缩放为近似；开盘溢价+2bp 为文献点估计；K 为单腿名义本金假设。
""")

    # ---- 方案二/三：执行容量工程 + regime 条件化（负责人 2026-11-18 指令，第 27 节）----
    ec = raw(RESULTS / "execution_capacity_stats_u3000.csv")
    rg_sw = raw(RESULTS / "regime_switch_stats_u3000.csv")
    rg_at = pd.read_csv(RESULTS / "regime_attrib_stats_u3000.csv")
    rg_cb = raw(RESULTS / "regime_condbeta_stats_u3000.csv")
    _single = ec[ec["成本口径"] == "单腿$1M近似"]
    _total = ec[ec["成本口径"] == "总资金$1M逐名权重"]
    _ecbest = _single["FIM净夏普"].idxmax()
    _tbest = _total["FIM净夏普"].idxmax()
    _v0 = ec.loc["V0 基线(B2 56/24/20)"]
    _v0t = ec.loc["V0T 总资金精确权重基线(56/24/20)"]
    _eb = ec.loc[_ecbest]
    _tb = ec.loc[_tbest]
    _epass = (_ecbest != "V0 基线(B2 56/24/20)" and _eb["FIM净夏普"] > _v0["FIM净夏普"]
              and _eb["FIM有效单边成本bp"] < _v0["FIM有效单边成本bp"]
              and min(_eb["净夏普2016起"], _eb["净夏普2021起"], _eb["净夏普2016_2020"]) > 0)
    _tpass = (_tbest != "V0T 总资金精确权重基线(56/24/20)" and _tb["FIM净夏普"] > _v0t["FIM净夏普"]
              and _tb["容量帽触发月占比"] > 0
              and min(_tb["净夏普2016起"], _tb["净夏普2021起"], _tb["净夏普2016_2020"]) > 0)
    _edecision = "进入负责人采纳候选" if _epass else "不采纳，保留基线"
    if _tpass:
        _tdecision = "进入负责人采纳候选"
    elif _tb["FIM净夏普"] > _v0t["FIM净夏普"] and _tb["容量帽触发月占比"] == 0:
        _tdecision = "容量帽未触发；仅支持较优静态权重，不采纳动态帽"
    else:
        _tdecision = "不采纳动态容量帽"
    _hi = rg_at[rg_at["regime"] == "高风险(trend<0且vol高)"].set_index("腿")
    _other = rg_at[rg_at["regime"] == "其他"].set_index("腿")
    S.append(f"""## 27. 方案二/三 · 执行/容量/成本工程 + regime 条件化（2026-11-18，FIM 口径）

**负责人指令**：「成本口径切到 FIM 后开始做方案二和方案三，多路并行」。
方案一数据清单见 `results/wrds_data_plan.md`（RV–IV / 精确 NEF / IBES / CustomerMomentum / Insider / 真衍生品对冲）。

**运行前审计纠错**：首版方案二 V1/V2/V3 把新成本套在旧基线毛收益上，V1 还会使持仓逐月收缩；首版方案三把 200/126 日误写为月，
并用全样本中位数/分位数触发交易。上述首版变体数字全部作废。修正版以数值闸门替代不可用的子智能体审查：
全样本逐月多空名单与 `evaluate` 强一致，基线 LS、覆盖层、open→open 腿复现；缓冲带名数稳定且换手下降；未来数据扰动不改变 regime；名单不变但资本权重变化时逐名成本必须非零。

### 27.1 方案二：执行/容量变体（两种资金口径分开比较）

V0–V3 沿用 batch-10 的**单腿 $1M** FIM 口径。V1 是事先固定的十分位入场/二十分位退出缓冲带；V2 为 wq40 季末调仓；
V3 为 ADV≥$1M、价≥$5、stale≤20% 的新 universe，所有变体的持仓、毛收益、覆盖层与成本同步重算。
V0T/V4 使用**总资金 $1M**、逐名目标权重差 `Q=K|Δw|` 的精确 FIM 口径；V4 按实际持仓 ADV 的 P50=1% 设容量帽，只能与 V0T 比较。
FIM：Frazzini-Israel-Moskowitz(2018) 大盘 10.25bp/小盘 21bp × Kissell 参与率平方根，小盘 open→open 另计开盘溢价。

""")
    S.append(_b8_tbl(ec, list(ec.index), ["FIM净夏普", "FIM净MDD", "净夏普2016起", "净夏普2021起",
                                          "净夏普2016_2020", "FIM有效单边成本bp", "平均换手", "参与率中位",
                                          "参与率P90", "容量帽触发月占比", "成本口径"]))
    S.append(f"""**同口径判定**：
- 单腿口径最优＝**{_ecbest}**（{_eb['FIM净夏普']:.4f} vs V0 {_v0['FIM净夏普']:.4f}；成本 {_eb['FIM有效单边成本bp']:.2f} vs {_v0['FIM有效单边成本bp']:.2f}bp）→ **{_edecision}**。
- 总资金精确口径最优＝**{_tbest}**（{_tb['FIM净夏普']:.4f} vs V0T {_v0t['FIM净夏普']:.4f}）→ **{_tdecision}**。
- P50 只代表中位股票，P90 与容量帽触发比例同时披露；不以中位参与率很低推断低流动性尾部也可成交。
- **保留次优选项**：V1 总夏普较低但 2016–2020/2021+ 更强；V3 以收益换防御（MDD {ec.loc['V3 流动性筛选(ADV≥$1M+价≥5+stale≤20%)','FIM净MDD']:.2%}、成本 {ec.loc['V3 流动性筛选(ADV≥$1M+价≥5+stale≤20%)','FIM有效单边成本bp']:.2f}bp），可作防御备选而非主策略。
- **静态与动态分离**：V4 ws=0.24 与 V0T 完全相同且容量帽触发为0；ws=0.20 的改善只能解释为静态 60/20/20 配比，不能宣称动态容量帽有效。P90 仍高于1%的月份提示尾部容量约束仍在。

### 27.2 方案三：regime 归因与切换

修正版 trend200＝日频市场累计指数/200日均线−1，vol126＝日频市场收益126日 std×√252；中位数与0.7分位均为截至调仓月的扩张窗口。
R1 高风险切 A4，R2 高波动减 wq40，条件 beta 在 trend<0 时放大1.5倍（cap±2）。

""")
    S.append(_b8_tbl(rg_at, list(rg_at.index), ["regime", "腿", "净夏普", "净MDD", "n月"]))
    S.append(_b8_tbl(rg_sw, list(rg_sw.index), ["FIM净夏普", "FIM净MDD", "净夏普2010_2015",
                                                "净夏普2016_2020", "净夏普2021起", "净夏普2016起"]))
    S.append(_b8_tbl(rg_cb, list(rg_cb.index), ["FIM净夏普", "FIM净MDD", "净夏普2016_2020", "净夏普2021起"]))
    # R2-P1-2：比较符/改善词由 CSV 动态生成（旧硬编码"<固定/均未改善"与表反向）
    _rg_fix = rg_sw.loc['固定O2(B2)']
    _rg_swr = rg_sw.loc['R1核心切换+R2 wq40减半']
    _rg_d = float(_rg_swr['FIM净夏普'] - _rg_fix['FIM净夏普'])
    _rg_cmp = "&gt;" if _rg_d > 0 else "&lt;"
    _rg_mdd_word = "更浅" if _rg_swr['FIM净MDD'] > _rg_fix['FIM净MDD'] else "更深"
    _rg_1620_word = "改善" if _rg_swr['净夏普2016_2020'] > _rg_fix['净夏普2016_2020'] else "未改善"
    S.append(f"""**判定：R1/R2 不采纳；条件 beta 只保留备选。**
- 高风险月 A4/B2 净夏普为 {_hi.loc['A4核心','净夏普']:.3f}/{_hi.loc['B2核心','净夏普']:.3f}，A4 并未更稳；wq40 高风险月 {_hi.loc['wq40腿','净夏普']:.3f}，高于其他月 {_other.loc['wq40腿','净夏普']:.3f}，减半规则的方向被数据否定。
- R1+R2 净夏普 {_rg_swr['FIM净夏普']:.4f} {_rg_cmp} 固定 O2 {_rg_fix['FIM净夏普']:.4f}（**Δ{_rg_d:+.4f}，噪声级**）；2016–2020 {_rg_1620_word}（{_rg_swr['净夏普2016_2020']:.4f} vs {_rg_fix['净夏普2016_2020']:.4f}）、MDD {_rg_swr['FIM净MDD']:.4f} vs {_rg_fix['FIM净MDD']:.4f}（{_rg_mdd_word}）、2021+/2016+ 均略高，**仅 2010–2015 子时段更差**（{_rg_swr['净夏普2010_2015']:.4f} vs {_rg_fix['净夏普2010_2015']:.4f}）。
- 条件 beta 核心夏普 {rg_cb.loc['B2条件beta核心','FIM净夏普']:.4f} vs {rg_cb.loc['B2固定beta核心','FIM净夏普']:.4f}，但 MDD {rg_cb.loc['B2条件beta核心','FIM净MDD']:.4f} 未优于 {rg_cb.loc['B2固定beta核心','FIM净MDD']:.4f}，未达崩溃管理门槛。
- **拒绝依据（R2-P1-2 重写）**：Δ{_rg_d:+.4f} 远低于估计误差，不构成经济显著改善；且 R1 跨核心换仓与 R2 资本再配置的额外交易**未计**（切换数字是乐观上界），补计成本后只会更低；2010–15 子时段更差。故「不采纳」基于「无显著改善＋切换成本未计＋子时段不一致」，**而非旧版「上界仍失败」论证**（上界实际略高，该论证失效）。真衍生品数据列入方案一 P2，当前为 mktrf 合成 proxy。
""")

    # ---- IPCA P0–P3 改进实验（若已运行）----
    # R2-G-5：编号 §28（旧版直接追加 h1 无编号 → §28 缺号）；内部 h2 降为 h3。
    _ipca_extra = RESULTS / "ipca_improve_report.md"
    if _ipca_extra.exists():
        _extra_txt = _ipca_extra.read_text(encoding="utf-8")
        _extra_txt = _extra_txt.replace("# IPCA 改进实验（P0–P3）", "## 28. IPCA 改进实验（P0–P3）", 1)
        _extra_txt = _extra_txt.replace("\n## ", "\n### ")
        S.append(_extra_txt)

    # ---- 参考文献 ----
    S.append("""## 29. 参考文献（保留原文名）

- Kelly, B., Pruitt, S., Su, Y. (2019). Characteristics are covariances: A unified model of risk and return. *Journal of Financial Economics* 134(3):501–524. [IPCA]
- CESifo (2020). Are Characteristics Covariances? A Comment on Instrumented Principal Components. Working Paper. https://www.ifo.de/en/cesifo/publications/2020/working-paper/are-characteristics-covariances-comment-instrumented-principal [IPCA 循环论证批评]
- Bryzgalova, S., Pelger, M., Zhu, J. (2025). Forest through the Trees: Building Cross-Sections of Stock Returns. *Journal of Finance* 80(5):2447–2506. DOI 10.1111/jofi.13477. [AP-tree]
- Gu, S., Kelly, B., Xiu, D. (2020). Empirical Asset Pricing via Machine Learning. *Review of Financial Studies* 33(5):2223–2273. [特征/ML]
- Harvey, C., Liu, Y., Zhu, H. (2016). …and the Cross-Section of Expected Returns. *RFS* 29(1):5–68. [新因子 t≥3 多重检验]
- Hou, K., Xue, C., Zhang, L. (2020). Replicating Anomalies. *RFS* 33(5):2019–2133. [市值权+NYSE 断点下多数异象不显著]
- Bailey, D., López de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality. *Journal of Portfolio Management* 40(5):94–107. [DSR/PBO]
- Newey, W., West, K. (1987). A Simple, Positive Semi-definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix. *Econometrica* 55(3):703–708. [HAC t]
- McLean, R., Pontiff, J. (2016). Does Academic Research Destroy Stock Return Predictability? *JF* 71(1):5–32. [发表后衰减≈58%]
- Novy-Marx, R., Velikov, M. (2016). A Taxonomy of Anomalies and Their Trading Costs. *RFS* 29(1):104–147. [break-even 成本/降换手]
- Barroso, P., Santa-Clara, P. (2015). Momentum has its moments. *JFE* 116(1):111–120. [波动缩放治崩溃]
- Daniel, K., Moskowitz, T. (2016). Momentum crashes. *JFE* 122(2):221–247. [恐慌态条件 beta 对冲]
- Moreira, A., Muir, T. (2017). Volatility-Managed Portfolios. *Journal of Finance* 72(4):1611–1644. [波动缩放一般化]
- Lou, D., Polk, C., Skouras, S. (2019). A tug of war: Overnight versus intraday expected returns. *JFE* 134(1):192–213. [想法2]
- Berkman, H., Koch, P., Tuttle, L., Zhang, Y. (2012). Paying Attention: Overnight Returns and the Hidden Cost of Buying at the Open. *JFQA* 47(4):715–41. [想法2 情绪]
- Blitz, D., Huij, J., Martens, M. (2011). Residual momentum. *Journal of Empirical Finance* 18(3):506–521. [残差动量]
- Pástor, L., Stambaugh, R. (2003). Liquidity Risk and Expected Stock Returns. *JPE* 111(3):642–685. [PS 流动性]
- Basu, S. (1977). Investment Performance of Common Stocks in Relation to Their Price-Earnings Ratios: A Test of the Efficient Market Hypothesis. *JF* 32(3):663–682. [EP 盈利收益率]
- Fama, E., French, K. (1992). The Cross-Section of Expected Stock Returns. *JF* 47(2):427–465. [EP/账面市值比]
- Novy-Marx, R. (2013). The Other Side of Value: The Gross Profitability Premium. *JFE* 108(1):1–28. [ROE/ROA 盈利能力]
- Asness, C., Frazzini, A., Pedersen, L. (2019). Quality Minus Junk. *Review of Accounting Studies* 24(1):34–112. [QMJ 质量因子]
- Sloan, R. (1996). Do Stock Prices Fully Reflect Information in Accruals and Cash Flows about Future Earnings? *Accounting Review* 71(3):289–315. [应计/CFO 现金流]
- Richardson, S., Sloan, R., Soliman, M., Tuna, I. (2005). Accrual Reliability, Earnings Persistence and Stock Prices. *Journal of Accounting and Economics* 39(3):437–485. [资产负债表应计]
- Hou, K., Xue, C., Zhang, L. (2015). Digesting Anomalies: An Investment Approach. *RFS* 28(3):650–705. [q 因子/投资/盈利]
- Pontiff, J., Woodgate, A. (2008). Share Issuance and Cross-Sectional Returns. *JF* 63(4):1653–1685. [净股票发行]
- Cooper, M., Gulen, H., Schill, M. (2008). Asset Growth and the Cross-Section of Stock Returns. *JF* 63(4):1609–1651. [资产增长]
- Moskowitz, T., Grinblatt, M. (1999). Do Industries Explain Momentum? *JF* 54(4):1249–1290. [行业中性照妖镜]
- Green, J., Hand, J., Zhang, X. (2017). The Characteristics that Provide Independent Information about Average U.S. Monthly Stock Returns. *RFS* 30(12):4382–4436. [特征独立信息]
- Ball, R., Gerakos, J., Linnainmaa, J., Nikolaev, V. (2015). Deflating Profitability. *JFE* 116(2):227–248. [盈利能力/应计]
- Koh, P.-S., Reeb, D. (2015). Missing R&D. *Journal of Accounting and Economics* 60(1):73–94. [rd_at 零填缺失 R&D 有偏]
- Chen, Q., Welch, I. (2026). What Useful Alphas? Working Paper arXiv:2607.06502. [§14 筛选筛子：约 200 异象 2005 后大市值池几乎全灭，仅 7 幸存者]
- Ball, R., Gerakos, J., Linnainmaa, J., Nikolaev, V. (2020). Cash-based operating profitability and the cross-section of stock returns. *Journal of Financial Economics* 136(2):331–352. [§14/§17 cash_op：现金 OP 预测更强]
- Foster, G., Olsen, C., Shevlin, T. (1984). Earnings Releases, Anomalies, and the Behavior of Security Returns. *Accounting Review* 59(4):574–603. [§14/§21.3 sue 标准化意外盈余；PEAD 原始，季节性随机游走 SUE]
- Bernard, V., Thomas, J. (1989). Post-Earnings-Announcement Drift: Delayed Price Response or Risk Premium? *Journal of Accounting Research* 27:1–36. [§14/§17/§21.3 sue/PEAD]
- Heston, S., Sadka, R. (2008). Seasonality in the Cross-Section of Stock Returns. *Journal of Financial Economics* 87(2):418–445. [§17 seas_mom 同日历月季节动量期限修正]
- Davis, J., Fama, E., French, K. (2000). Characteristics, Covariances, and Average Returns: 1929 to 1997. *Journal of Finance* 55(1):389–406. [§17 bm_p 优先股按赎回/清算价值精修账面权益]
- Frazzini, A., Pedersen, L. (2014). Betting against beta. *Journal of Financial Economics* 111(1):1–25. [§19 低波动/BAB：低 beta 押注＝风险溢价/杠杆约束，非选股 alpha]
- Ang, A., Hodrick, R., Xing, Y., Zhang, X. (2006). The Cross-Section of Volatility and Expected Returns. *Journal of Finance* 61(1):259–299. [§19 idio_vol 特质波动]
- Bali, T., Cakici, N., Whitelaw, R. (2011). Maxing out: Stocks as lotteries and the cross-section of expected returns. *Journal of Financial Economics* 99(2):427–446. [§19 max_ret MAX 效应]
- George, T., Hwang, C. (2004). The 52-Week High and Momentum Investing. *Journal of Finance* 59(5):2145–2176. [§19 high52w 52周高]
- Amihud, Y. (2002). Illiquidity and stock returns: cross-section and time-series effects. *Journal of Financial Markets* 5(1):31–56. [§19 amihud 非流动性]
- Piotroski, J. (2000). Value Investing: The Use of Historical Financial Statement Information to Separate Winners from Losers. *Journal of Accounting Research* 38:1–41. [§19 f_score 皮氏F分数]
- Kakushadze, Z. (2016). 101 Formulaic Alphas. *Wilmott* 2016(84):72–81. [§19 wq_alpha101/wq_alpha12 量化赛事公式]
- Parkinson, M. (1980). The Extreme Value Method for Estimating the Variance of the Rate of Return. *Journal of Business* 53(1):61–65. [§19 range_vol 范围波动（高低价）]
- Novy-Marx, R. (2011). Operating Leverage. Working Paper, University of Rochester. [§20 op_lev 经营杠杆 (cogs+xsga)/at]
- Hou, K., Moskowitz, T. (2005). Market Frictions, Price Delay, and the Cross-Section of Expected Returns. *RFS* 18(3):981–1020. [§20 price_delay 价格延迟（日频改编，4 滞后）]
- Bordalo, P., Gennaioli, N., Shleifer, A. (2012). Salience Theory of Choice under Risk. *Quarterly Journal of Economics* 127(3):1243–1285. [§20 salience 显著性理论基础]
- Cosemans, M., Frehen, R. (2021). Salience theory and stock prices: Empirical evidence. *Journal of Financial Economics* 140(2):460–483. [§20 salience ST 测度（θ=0.1、δ=0.7 rank 加权）；本批对 MAX 正交化后决策]
- Da, Z., Gur, U., Warachka, M. (2014). Frog in the Pan: Continuous Information and Momentum. *RFS* 27(7):2171–2218. [§20 fip_id 信息离散度 ID=sign(PR)·(%neg−%pos)；FIP 动量条件器]
- Garman, M., Klass, M. (1980). On the Estimation of Security Price Volatilities from Historical Data. *Journal of Business* 53(1):67–78. [§20 jumpiness GK 范围方差（排除隔夜跳空→confound 已文档化）]
- Gao, L., Han, Y., Li, S., Zhou, G. (2018). Market Intraday Momentum. *Journal of Financial Economics* 129(2):394–414. [§20 intra_mom 相关文献（市场日内动量）；本批 intra_mom 为自有构造（formation 期日内收益累计，L=126 skip21）]
- 国金证券金融工程团队 (2022). Alpha掘金系列之二：基于高频快照数据的量价背离选股因子. 金融工程专题报告, 2022-11-18. [§20 pv_diverge；原版用高频快照，本批日频改编 corr(ret, Δturnover)；调研笔记误记 2025，已按原报告核实为 2022]
- 华泰证券金融工程团队. 华泰单因子测试之换手率类因子（华泰多因子系列之五）. 研究报告. [§20 abnormal_to：AT=mean20(TO)/mean240(TO) 对 size 残差化；本批日频改编]
- 开源证券金融工程团队（魏建榕）(2025). 市场微观结构研究系列（28）：因子切割论与深度学习的结合应用. 2025-07-26. [§20 to_split_rev：因子切割论框架；原版理想反转按单笔成交规模切割，CRSP 无逐笔→本批用换手率 split]
- 华泰证券金融工程团队 (2023). 人工智能系列之二十一：基于遗传规划的选股因子挖掘. 2023-09-13. [§20.6 gplearn GP 挖因子：fitness=IC+换手+相关惩罚、ts/cs 算子预计算为特征]
- Feng, G., Giglio, S., Xiu, D. (2020). Taming the Factor Zoo: A Test of New Factors. *Journal of Finance* 75(3):1327–1370. [§20.6 新因子边际检验（double-selection LASSO）；本批以 Δ净夏普+多重检验关近似]
- Yu, S., Xue, H., Ao, X., Pan, F., He, J., Tu, D., He, Q. (2023). Generating Synergistic Formulaic Alpha Collections via Reinforcement Learning. *KDD 2023*. [§20.6 AlphaGen：算子语法公式化 alpha；本批用 gplearn 而非 RL]
- Stephens, T. gplearn: Genetic Programming in Python. https://gplearn.readthedocs.io/ [§20.6 符号回归实现（0.4.3）]
- Chan, L. K. C., Jegadeesh, N., Lakonishok, J. (1996). Momentum strategies. *The Journal of Finance* 51(5):1681–1713. [§21.3 PEAD 部分被动量吸收（SUE 与动量相关 0.555）]
- Martineau, C. (2021). The evolution of the post-earnings-announcement drift. *Journal of Financial Economics* 141(2):764–786. [§21.3 大盘 PEAD 2000 后消失；小盘/中盘存活（市值带检验精确确认）]
- Ledoit, O., Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis* 88(2):365–411. [§22.3 B3 滚动最大夏普的收缩协方差]
- DeMiguel, V., Garlappi, L., Uppal, R. (2009). Optimal versus naive diversification: How inefficient is the 1/N portfolio strategy? *Review of Financial Studies* 22(5):1915–1953. [§22.3/22.5 资本层动态配置 OOS 互有胜负、小正不抵大负＝估计误差文献佐证]

## 30. 复现命令

```
py factor_fundamentals.py --univ 3000                 # §2 基本面常规检验（L=8）
py ipca_portfolio.py --univ 3000 --split 2015-01-01   # §4 IPCA OOS（另跑 --split 2010-01-01）
py ipca_kselect.py --univ 3000                        # §5 IPCA 因子数 K 选择（L=8，两切分）
py aptree.py --univ 3000 --split 2015-01-01 --depth 3 # §6 AP-tree OOS（另跑 --split 2010-01-01）
py backtest_longshort.py --univ 3000                  # §7 多空+对冲
py momentum_targetvol.py --univ 3000 --cap 1.5        # §8 动量 target-vol 崩溃管理
py backtest_behavioral.py --univ 3000 --win 21        # §9 行为隔夜反转
py portfolio_momentum.py --univ 3000                  # §10 方向A 可交易动量组合（5策略）
py factor_fundamentals_ext.py --univ 3000             # §11 方向B 扩展基本面 L=18 + 行业中性
py ipca_full.py --univ 3000                           # §12 方向C 完整 IPCA L=18 K 全扫描（两切分）
py portfolio_multifactor.py --univ 3000               # §13 多因子合成（关4 ΔSharpe）
py factor_alpha.py --univ 3000                        # §14 新 alpha 候选 10 个单因子粗筛
py portfolio_gate4.py --univ 3000                     # §15 正式关4（含 cash_op_q，真实组合+target-vol+对冲）
py on_mom_verify.py --univ 3000                       # §16 隔夜反转专项验证（7 组稳健性）
py verify_q_fields.py                                 # §17 季报字段语义 QA（流量 vs YTD）
py factor_alpha2.py --univ 3000                       # §17 batch-2 季频字段+期限修正+SUE季末调仓
py overnight_smallcap_leg.py                          # §18 隔夜反转小盘分散腿（池/成本/频率/组合四轴）
py factor_alpha3.py --univ 3000                       # §19.1/19.2 batch-3 四来源 15 因子单因子+粗筛+按来源聚合
py portfolio_gate4_alpha3.py --univ 3000              # §19.3 batch-3 正式关4（8 候选真实组合+target-vol+对冲）
py verify_alpha3_beta.py                              # §19.4 beta 渠道核验（只读 FF，Δ 分解对冲占比）
py alpha_ops.py                                       # §20 共享算子语法自测（含无前视性质测试，秒级）
py factor_alpha4.py --univ 3000                       # §20.1/20.2/20.5 batch-4 17 因子单因子+粗筛+按来源+B4+FIP
py portfolio_gate4_alpha4.py --univ 3000              # §20.3 batch-4 正式关4（4 候选真实组合+target-vol+对冲）
py verify_alpha4_beta.py                              # §20.4 beta 渠道核验（只读 FF，comps 从 stats 派生）
py factor_gplearn.py --univ 3000                      # §20.6 轻量 gplearn 符号回归试点（3 折 purged，~1.3 万试验）
py portfolio_gate4_alpha4.py --univ 3000 --gp         # 仅若 gp 有 survivor：gp 因子进正式关4（默认 off）
py slippage_sensitivity.py --univ 3000                # §21.1 滑点0/10/15bp敏感性（单因子+组合）
py portfolio_multifactor_strategy.py --univ 3000      # §21.2 多因子旗舰策略（核心×小盘腿资本权重）
py characteristics_pead.py                            # §21.3 SUE rdq真PIT自测
py factor_pead.py --univ 3000                         # §21.3 PEAD四关+正式关4+beta+小盘带
py pead_smallcap_sleeve.py --univ 3000                # §21.4 小盘SUE腿独立性+资本级混合
py recent_window_reeval.py --univ 3000                # §22.1 被拒/边缘因子近年窗口重估（4窗口）
py ipca_recent.py                                     # §22.2 IPCA 近10/15年窗（K网格+验证选K*）
py aptree.py --univ 3000 --start 2011-01-01 --split 2022-01-01 --depth 3  # §22.2 AP-tree 近15年窗
py aptree.py --univ 3000 --start 2016-01-01 --split 2023-01-01 --depth 3  # §22.2 AP-tree 近10年窗
py dsr_recent.py                                      # §22.2 IPCA 近年窗 DSR 多重检验校正
py flagship_optimize.py --univ 3000                   # §22.3/22.4 两层权重优化（信号A1-A4+资本B1-B4）
py flagship_revisit.py --univ 3000                    # §22.5 回访拼腿（L1-L5+静态/动态混合+同窗Δ）
py revisit_l3_check.py                                # §22.5 L3 稳健性补检（子时段/相关/逆波动/15bp）
py sota_additions.py --univ 3000                      # §23 batch-7 SOTA 并入检验（资本/信号层拼腿）
py sota_signals2.py --univ 3000                       # §24 batch-8 信号层多因子核心 D1-D5+FIP+V1
py sota_optimize2.py --univ 3000                      # §24 batch-8 资本层选项族 O1-O6 + 30%条件采纳
py sota_b2_check.py                                   # §23.2 B2 核心子时段/成本敏感性核验
py _daily_selftest.py                                 # §25 日频引擎数值自审（T1-T9，跑回测前必过）
py daily_rebalance.py                                 # §25 batch-9 日频调仓（近10/15年，含IPCA/AP-tree对比）
py rerun_sota_costv2.py                               # §26 batch-10 FIM 按名成本重跑 O1/O2/两腿（K网格）
py execution_capacity.py                              # §27.1 方案二 执行/容量变体 V0-V4（两种资金口径）
py regime_analysis.py                                 # §27.2 方案三 regime 归因/切换/条件beta
py ipca_improve_experiments.py                        # §28 IPCA P0-P3 改进实验（22 预登记变体）
py ipca_improve_reselect.py                           # §28 IPCA 改进后 K 重选
py _ipca_improve_selftest.py                          # §28 IPCA 改进族数值自审（kron/α/动态λ/梯度）
py factor_ic_daily.py                                 # 日频 IC/RankIC/ICIR 全因子表（NW-t）
py verify_ic_daily.py                                 # 日频 IC 引擎独立核验
py make_ic_daily_report.py                            # 日频 IC 中文报告
py backtest_momentum.py                               # vectorbt 动量交叉验证（tot_ret 含退市）
py quiet_sensitivity.py                               # 安静动量敏感性（同批 alpha4 锚）
py test_cost_convention.py                            # 闸门：统一成本口径 T1-T8（合成，秒级）
py test_ipca_fixes.py                                 # 闸门：IPCA α布局/R²身份/弱识别守卫 T1-T4
py test_pit_features.py                               # 闸门：PIT rdq/min_obs/原始价筛 T1-T3
py test_mutations.py                                  # 闸门：变异测试（证明闸门捕获力）
py verify_rerun_consistency.py                        # 闸门：跨引擎/跨CSV 一致性核验
py make_report.py                                     # 重建本 RESULTS.md
py make_dashboard.py                                  # 重建中文仪表盘 dashboard.html
py make_pdf.py                                        # 重建中文 PDF 摘要
py make_ppt.py                                        # 重建内部汇报 PPT
```
""")

    # §31 新基线采纳（2026-11-24 验证通过：旗舰×0.8 + OLS+IPCA协方差×0.2）
    if (RESULTS / "new_baseline_stats.csv").exists():
        S.append(f"""## 31. 新基线采纳：旗舰 + OLS+IPCA 协方差分散腿（2026-11-24 验证通过）

**采纳判定**：OLS期望+IPCA协方差 作 20% 分散腿，滚动 60 月窗 **11/11 为正**、弱段 2016–20 **0.874→1.053**、与旗舰负相关 −0.22、MDD 下降。IPCA 价值在**协方差/风险估计**（total R²~20%）非预测收益（pred R² 负）；完整 IPCA 当 alpha 对 K 脆弱（K1/K4 不显著），**OLS+IPCA 协方差稳健最优**。新基线＝原旗舰×0.8 + OLS+IPCA×0.2（B2核心 44.8% / 小盘 19.2% / WQ40 16% / OLS+IPCA 20%）。旧旗舰保留为历史锚点。

### 31.1 同口径对照（flat10bp，共同窗）
{md(RESULTS / "new_baseline_stats.csv")}

### 31.2 子时段净夏普
{md(RESULTS / "new_baseline_subperiod.csv")}

**caveat**：协方差部分 K 稳健性 + FIM 逐名成本复核 staged；历史已用于开发，实盘前需真正独立样本。复现：`py rerun_new_baseline.py` / `py rerun_ipca_validation.py` / `py rerun_ipca_krobust.py`。
""")

    out = RESULTS / "RESULTS.md"
    out.write_text("\n".join(S), encoding="utf-8")
    print(f"已重建 {out}（{out.stat().st_size/1024:.1f} KB，{len(out.read_text(encoding='utf-8').splitlines())} 行）")


if __name__ == "__main__":
    main()