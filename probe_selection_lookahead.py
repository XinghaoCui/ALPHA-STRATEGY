"""独立探针：建仓选股是否用了未来信息（提示词 Section 二·1）。

机制：evaluate / ls_names2(stock_monthly) 在分组前按【未来收益 f 的可得性】dropna，
等于在建仓日 t 用「该股下月是否有退出价/收益记录」筛排名宇宙——前视。
本探针固定建仓日，只把某只候选股的未来退出价改缺失，检查当日排序/分组/目标权重：
  旧口径：该股被剔出宇宙 → 十分位边界移动 → 其他股分组/目标名单改变（前视实锤）。
  修正口径：名单仅按 ≤t 信号+市值生成，该股仍在原十分位；缺失收益只影响随后损益。

合成小例子（不依赖 CRSP，可重跑、可作变异闸门）。用法：py probe_selection_lookahead.py
"""
from __future__ import annotations
import numpy as np
import pandas as pd

NQ = 10


def old_select(s: pd.Series, f: pd.Series, m: pd.Series):
    """旧口径：dropna(s,f,m) 后排名分组（复现 evaluate:99 / ls_names2:74）。"""
    df = pd.DataFrame({"s": s, "f": f, "m": m}).dropna(subset=["s", "f", "m"])
    df = df[df["m"] > 0]
    q = pd.qcut(df["s"].rank(method="first"), NQ, labels=False)
    long_names = set(df.index[q == NQ - 1])
    short_names = set(df.index[q == 0])
    return long_names, short_names, q


def fixed_select(s: pd.Series, f: pd.Series, m: pd.Series):
    """修正口径：仅 dropna(s,m)（≤t 信息）排名分组；f 缺失不参与选股。"""
    df = pd.DataFrame({"s": s, "m": m}).dropna(subset=["s", "m"])
    df = df[df["m"] > 0]
    q = pd.qcut(df["s"].rank(method="first"), NQ, labels=False)
    long_names = set(df.index[q == NQ - 1])
    short_names = set(df.index[q == 0])
    return long_names, short_names, q


def main():
    rng = np.random.default_rng(20261119)
    n = 60
    cols = pd.Index(range(1000, 1000 + n), name="permno")
    s = pd.Series(rng.normal(0, 1, n), index=cols)          # ≤t 信号
    m = pd.Series(rng.uniform(1e8, 1e10, n), index=cols)    # ≤t 市值
    f = pd.Series(rng.normal(0.01, 0.05, n), index=cols)    # 未来收益（建仓日不可知）

    L0, S0, q0 = old_select(s, f, m)
    Lf0, Sf0, qf0 = fixed_select(s, f, m)
    # 基线：两口径名单一致（f 全有效时）
    assert L0 == Lf0 and S0 == Sf0, "基线两口径应一致"

    # 探针：选一只多头候选股，把它的未来收益改缺失
    victim = sorted(L0)[0]
    f_missing = f.copy()
    f_missing.loc[victim] = np.nan

    L_old, S_old, q_old = old_select(s, f_missing, m)
    L_fix, S_fix, q_fix = fixed_select(s, f_missing, m)

    print("=== 探针：固定建仓日，仅把多头候选股 %d 的未来退出价改缺失 ===" % victim)
    print("旧口径多头名单变化:", "是（前视！）" if L_old != L0 else "否")
    print("  旧口径多头股数 %d → %d" % (len(L0), len(L_old)))
    moved_old = sum(1 for c in cols if c in q0.index and c in q_old.index and q0[c] != q_old[c])
    print("  旧口径其他股分组移动数:", moved_old)
    print("修正口径多头名单变化:", "是" if L_fix != Lf0 else "否（名单仅用≤t信息）")
    moved_fix = sum(1 for c in cols if c in qf0.index and c in q_fix.index and qf0[c] != q_fix[c])
    print("  修正口径其他股分组移动数:", moved_fix)
    print("  修正口径受害股仍在多头:", victim in L_fix)

    # 闸门断言
    assert L_old != L0, "旧口径应受未来缺失影响（证明前视存在）"
    assert L_fix == Lf0 and S_fix == Sf0, "修正口径名单不应受未来缺失影响"
    assert moved_fix == 0, "修正口径其他股分组不应移动"
    assert victim in L_fix, "修正口径受害股仍按≤t信号留在原组"
    print("\nPASS：旧口径选股依赖未来收益可得性（前视实锤）；修正口径名单仅用≤t信息。")
    print("（受害股缺失收益的损益处理另由明文规则：缺失退出价≠退市现金流，见 fix 实现。）")


if __name__ == "__main__":
    main()