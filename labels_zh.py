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
    "LS_ann": "多空年化", "LS_sharpe": "多空夏普",
    "net_ann": "净年化", "net_sharpe": "净夏普", "turnover": "换手率",
    "ann": "年化", "sharpe": "夏普", "mdd": "最大回撤", "calmar": "卡玛比",
    "ann_return": "年化收益", "ann_vol": "年化波动", "vol": "年化波动",
    "mean_overnight_bp": "隔夜均值(bp)", "mean_intraday_bp": "日内均值(bp)",
    "IC_t_NW": "IC NW-t", "LS_t_NW": "多空NW-t",
    "IC_00_07": "IC(00-07)", "IC_08_15": "IC(08-15)", "IC_16_25": "IC(16-25)",
    "node": "节点", "depth": "深度", "weight": "权重",
    # IPCA 因子数 K 选择（验证集选 K，测试集诚实评估）
    "K": "因子数K", "val_sharpe": "验证夏普", "val_netsharpe": "验证净夏普",
    "val_r2": "验证预测R²", "test_sharpe": "测试夏普", "test_netsharpe": "测试净夏普",
    "test_r2": "测试预测R²", "test_ann": "测试年化", "test_mdd": "测试回撤",
    "val_to": "验证换手", "test_to": "测试换手",
    "test_maxw": "测试最大权重", "test_effN": "测试有效持仓数",
    # 动量 target-vol 崩溃管理
    "skew": "偏度", "kurt": "峰度", "cvar95": "CVaR95",
    "target": "目标波动", "cap": "杠杆帽",
    # 含成本（净）列：K 选择 choice 表 / target-vol stats 表
    "净_ann": "净年化", "净_sharpe": "净夏普", "净_mdd": "净最大回撤",
    "净_calmar": "净卡玛比", "净_skew": "净偏度", "净_kurt": "净峰度",
    "净_cvar95": "净CVaR95",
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
    # 特征短名（characteristics.py）-> 中文
    "size": "规模(对数市值)", "bm": "账面市值比", "gp": "毛利率",
    "ag": "资产增长", "accr": "应计利润", "lev": "杠杆",
    "mom": "动量(12-1)", "rev": "短期反转(1月)",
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
}


def zh(df: pd.DataFrame) -> pd.DataFrame:
    """把列名、行索引标签与索引名替换为中文（未收录的保持原样）。"""
    out = df.rename(columns=COL_ZH).rename(index=ROW_ZH)
    if out.index.name is not None:
        out.index.name = COL_ZH.get(out.index.name, ROW_ZH.get(out.index.name, out.index.name))
    return out