"""中文标签映射（负责人 2026-11-14：可视化与报告一律中文，仅参考文献保留原文名）。

供 make_dashboard.py 与 backtest_*.py 共用，保证仪表盘与 RESULTS.md 报告
的表头 / 行名（因子、变体）中文一致。数值格式化在各调用方完成后再套用本映射。
"""
from __future__ import annotations

import pandas as pd

# 列名 -> 中文
COL_ZH = {
    "factor": "因子", "freq": "频率", "months": "月数",
    "IC": "秩IC均值", "ICIR": "IC信息比", "IC_t": "IC t值",
    "IC_neu": "市值中性IC", "ICIR_neu": "中性IC信息比",
    "IC_indneu": "行业中性IC", "IC_indneu_NW": "行业中性IC NW-t",
    "coverage": "覆盖率", "cov_indneu": "行业中性覆盖率",
    "LS_ann": "多空年化", "LS_sharpe": "多空夏普",
    "net_ann": "净年化", "net_sharpe": "净夏普", "turnover": "换手(双腿和)",
    "ann": "年化", "sharpe": "夏普", "mdd": "最大回撤", "calmar": "卡玛比",
    "ann_return": "年化收益", "ann_vol": "年化波动", "vol": "年化波动",
    "mean_overnight_bp": "隔夜均值(bp)", "mean_intraday_bp": "日内均值(bp)",
    "IC_t_NW": "IC NW-t", "LS_t_NW": "多空NW-t",
    "IC_00_07": "IC(00-07)", "IC_08_15": "IC(08-15)", "IC_16_25": "IC(16-25)",
    "node": "节点", "depth": "深度", "weight": "权重",
    # IPCA 因子数 K 选择（验证集选 K，测试集诚实评估）
    "K": "因子数K", "val_sharpe": "验证夏普", "val_netsharpe": "验证净夏普",
    "val_total_r2": "验证totalR²(横截面拟合)", "val_pred_r2": "验证预测R²",
    "test_sharpe": "测试夏普", "test_netsharpe": "测试净夏普",
    "test_total_r2": "测试totalR²(横截面拟合)", "test_pred_r2": "测试预测R²",
    "test_ann": "测试年化", "test_mdd": "测试回撤",
    "val_to": "验证换手", "test_to": "测试换手",
    "test_maxw": "测试最大权重", "test_effN": "测试有效持仓数",
    # 动量 target-vol 崩溃管理
    "skew": "偏度", "kurt": "峰度", "cvar95": "CVaR95",
    "target": "目标波动", "cap": "杠杆帽",
    # 含成本（净）列：K 选择 choice 表 / target-vol stats 表
    "净_ann": "净年化", "净_sharpe": "净夏普", "净_mdd": "净最大回撤",
    "净_calmar": "净卡玛比", "净_skew": "净偏度", "净_kurt": "净峰度",
    "净_cvar95": "净CVaR95",
    # 完整 IPCA / 多因子合成（2026-11-14 扩展）
    "换手": "换手(双腿和)", "overlay": "叠加", "q": "十分位",
    "Δ净夏普": "Δ净夏普(关4)",
    # alpha 候选筛选 / 隔夜反转专项 / batch-2（2026-11-14 扩展）
    "NW_t": "NW-t", "定向净夏普": "定向净夏普", "月数": "月数",
    "n_months": "月数",
    "平均杠杆": "平均杠杆", "备注": "备注", "条件": "条件",
    "sum4_over_annual": "四季和/年报", "q4_over_annual": "Q4/年报",
    "单调比例": "单调比例", "判定": "判定", "字段": "字段",
    "年报对照": "年报对照", "先验": "先验", "样本": "样本",
    # 成分相关矩阵列名（corr 表两轴都需中文）
    "mom": "动量", "cash_op": "现金经营盈利", "cash_op_q": "季度现金经营盈利",
    "rd_op": "R&D调整经营盈利", "on_rev": "隔夜反转",
    "ep": "盈利收益率(EP)", "cfo_at": "现金流盈利",
    "pv_diverge": "量价背离", "to_split_rev": "换手拆分反转",
    "quiet_mom": "安静动量", "intra_mom": "日内动量",
    # batch-5（2026-11-16）：滑点敏感性 / 多因子旗舰策略 / PEAD 小盘腿 列名
    "结构": "组合结构", "SUE权重": "SUE腿资本权重", "小盘权重": "小盘腿资本权重",
    "成本": "成本档", "带": "市值带",
    "Δvs旗舰": "Δ净夏普(vs旗舰)", "ΔvsC0": "Δ净夏普(vs C0核心)",
    "Δvs纯动量核心": "Δ净夏普(vs纯动量核心)", "Δvs同核心无腿": "Δ净夏普(vs同核心无腿)",
    "未缩放LS_beta": "未缩放LS市场beta", "未缩放LS_R2": "未缩放LS市场R²",
    "对冲贡献_corr_mk": "对冲贡献与市场相关",
    "Δ_仅目标波动": "Δ(仅目标波动)", "Δ_加对冲": "Δ(加对冲)",
    "独立": "独立于隔夜腿", "有增益": "资本级有增益",
}

# 行名（因子 / 变体 / 分组）-> 中文
ROW_ZH = {
    "raw_momentum": "原始动量(12-1)",
    "short_term_reversal": "短期反转(1月)",
    "residual_momentum": "残差动量(日频)",
    "residual_momentum_monthly": "残差动量(月频)",
    "ps_liquidity_beta": "PS流动性beta",
    "f_on": "隔夜反转", "f_gapw": "间隔加权隔夜反转", "f_lg": "仅长间隔隔夜",
    "f_it": "日内反转", "f_oni": "隔夜−日内差",
    "f_on_wk": "隔夜反转(周频)", "f_gapw_wk": "间隔加权(周频)",
    "LS_gross": "多空(毛)", "LS_net": "多空(净)",
    "LS_hedged_net": "多空+对冲(净)", "market(mktrf)": "市场基准",
    "long_gap(>=3d)": "长间隔(≥3天)", "normal(1d)": "正常(1天)",
    "F1": "潜因子F1", "F2": "潜因子F2", "F3": "潜因子F3", "F4": "潜因子F4",
    "F5": "潜因子F5", "F6": "潜因子F6", "F7": "潜因子F7", "F8": "潜因子F8",
    "F9": "潜因子F9", "F10": "潜因子F10", "F11": "潜因子F11", "F12": "潜因子F12",
    "F13": "潜因子F13", "F14": "潜因子F14", "F15": "潜因子F15", "F16": "潜因子F16",
    "F17": "潜因子F17", "F18": "潜因子F18",
    # 特征短名（characteristics.py）-> 中文
    "size": "规模(对数市值)", "bm": "账面市值比", "gp": "毛利率",
    "ag": "资产增长", "accr": "应计利润", "lev": "杠杆",
    "mom": "动量(12-1)", "rev": "短期反转(1月)",
    # 扩展基本面特征（characteristics.py EXT_FUND_CHARS，2026-11-14，L=8→18）-> 中文
    "ep": "盈利收益率(EP)", "roe": "净资产收益率(ROE)", "roa": "总资产收益率(ROA)",
    "cfo_at": "现金流盈利(CFO/资产)", "ato": "资产周转率", "pm": "利润率",
    "capx_at": "资本开支强度", "issuance": "净股票发行", "accr_bs": "资产负债表应计",
    "rd_at": "研发强度(R&D/资产)",
    # IPCA 组合优化变体（期望收益渠道 + 协方差渠道）-> 中文
    "IPCA_mu+IPCA_cov": "IPCA期望+IPCA协方差",
    "OLS_mu+IPCA_cov": "OLS期望+IPCA协方差",
    "IPCA_mu+PCA_cov": "IPCA期望+PCA协方差",
    "IPCA_mu+FF3_cov": "IPCA期望+FF3协方差",
    "OLS_mu+PCA_cov": "OLS期望+PCA协方差",
    "OLS_mu+FF3_cov": "OLS期望+FF3协方差",
    "AP-tree_SDF": "AP-tree SDF",
    # IPCA 因子数 K 选择：choice 表行名（K* 由验证集选出）
    "IPCA_K1": "IPCA·K=1", "IPCA_K2": "IPCA·K=2", "IPCA_K3": "IPCA·K=3",
    "IPCA_K4": "IPCA·K=4", "IPCA_K5": "IPCA·K=5", "IPCA_K6": "IPCA·K=6",
    "IPCA_K7": "IPCA·K=7", "IPCA_K8": "IPCA·K=8",
    "IPCA_K9": "IPCA·K=9", "IPCA_K10": "IPCA·K=10", "IPCA_K11": "IPCA·K=11",
    "IPCA_K12": "IPCA·K=12", "IPCA_K13": "IPCA·K=13", "IPCA_K14": "IPCA·K=14",
    "IPCA_K15": "IPCA·K=15", "IPCA_K16": "IPCA·K=16", "IPCA_K17": "IPCA·K=17",
    "IPCA_K18": "IPCA·K=18",
    # 完整 IPCA / 多因子组合变体（2026-11-14 扩展）
    "IPCA期望+IPCA协方差": "IPCA期望+IPCA协方差",
    "OLS期望+IPCA协方差": "OLS期望+IPCA协方差",
    "动量多空": "动量多空", "市值权": "市值权", "等权": "等权",
    # alpha 候选（characteristics_alpha.py，2026-11-14 第 17 节）-> 中文
    "op": "经营盈利(OP/资产)", "cash_op": "现金经营盈利", "rd_op": "R&D调整经营盈利",
    "debt_iss": "净债务发行", "dgp": "毛利率变化(ΔGP)", "droa": "ROA变化(ΔROA)",
    "sue": "标准化意外盈余(SUE)", "seas_mom": "季节性动量(原版同月)",
    "on_mom": "隔夜动量(12-1)", "oi_tug": "隔夜-日内拉锯",
    "on_rev": "隔夜反转",
    # batch-2 候选（characteristics_alpha2.py，2026-11-14 第 18 节）-> 中文
    "roe_q": "季度ROE", "roa_q": "季度ROA", "op_q": "季度经营盈利",
    "cash_op_q": "季度现金经营盈利", "rd_q": "季度研发强度",
    "accr_bs_q": "季度资产负债表应计", "bm_p": "账面市值比(精修优先股)",
    "seas_mom_hs": "季节性动量(修正同月)", "sue_q": "SUE(季末调仓)",
    # batch-4 B4 波动管理缩放器行名（2026-11-16 第 20 节）-> 中文
    "未缩放": "未缩放", "方向A_1overσ": "方向A（1/σ）",
    "MoreiraMuir_1overσ2": "Moreira-Muir（1/σ²）",
    # batch-4 corr 表行名（2026-11-16）
    "pv_diverge": "量价背离", "to_split_rev": "换手拆分反转",
    "quiet_mom": "安静动量", "intra_mom": "日内动量",
}


def zh(df: pd.DataFrame) -> pd.DataFrame:
    """把列名、行索引标签与索引名替换为中文（未收录的保持原样）。"""
    out = df.rename(columns=COL_ZH).rename(index=ROW_ZH)
    if out.index.name is not None:
        out.index.name = COL_ZH.get(out.index.name, ROW_ZH.get(out.index.name, out.index.name))
    return out