# A1 组合级目标波动 独立结果验收报告

- 验收对象：`results/fiveleg_improvement_20261201/` 之 a1_grid.csv（34 cell）/ a1_monthly.csv（4454 行）/ a1_stress.csv（170 行）/ a1_surface.csv（135 行）/ a1_config.json。
- 方法：独立复算，不导入生产代码、不跑全量（禁 CRSP 重载）。从 a1_monthly 原始列（ls_net/L/S/F/rf/leverage/sigma_hat/turnover）+ config 常数重新推导：13 个账本分项与 total_net（全部 4454 行）、全部 grid 指标（34 cell × 30+ 指标）、融资盈亏平衡（算术闭式 + 几何独立二分 200 轮）、RegT 诊断、全部 170 压力行、135 曲面值。rf 另从 `Data/ff_factors_daily.parquet` 独立日度复利按实现月（形成月+1）核对；BASE 与 `p03_pb/p03_stats.csv`（8 指标）及 `p03_pb/p03_ledger_monthly.csv`（131 行 total_net）逐行比对；杠杆日程从落盘 sigma 独立重推（desired=min(target/sigma,cap) + 相对缓冲 + warmup k=1）。
- 窗口：131 实现月 2015-02..2025-12（形成月 2015-01-30..2025-11-28，+1 偏移逐行核对通过）。config commit 7563246 == git HEAD。环境 py 3.14.4 / pandas 3.0.3 / numpy 2.4.6（与 config 一致）。
- 容差：内部复算 vs 落盘 1e-3（实际采用 1e-9 严判，最大偏差 5.0e-16）；舍入声称按声称精度核对；be_arith ±5bp。
- 复算脚本：`C:\Users\21696\AppData\Local\Temp\alphalab_audit_verify\verify_result_a1.py`，完整输出 `verify_a1_out.txt`（同目录）。

## 总体判定：PASS（39/39 项校验通过）

全部落盘数值可由月度序列独立重构（最大偏差 5e-16，远优于 1e-3 容差）；rf 与 FF 原始数据独立核对一致（9.9e-17）；BASE 与 p03_pb 锚点逐行差 0.0。2 项 minor 表述发现（cap2+ RegT 下限 74 vs 声称 77；W60 优于 W252 为 8/9 非全部），不影响数值验收。关键结论成立，附统计学保留意见（见第 7 项）。

## 逐项复算结果（对应任务 7 项）

| # | 验收项 | 复算 vs 落盘 | 判定 |
|---|--------|--------------|------|
| 1 | BASE 锚点 1.3662 / 6.24% / −3.57% | 从 BASE 月度重算：sharpe=1.366248（√12·mean(e)/std(e,ddof=1)，实现月 rf）、CAGR=6.2444%、MDD=−3.5673%（含起始净值1）。与落盘差 ≤1e-12；与 p03_pb/p03_stats.csv 8 指标差 0.0；BASE 131 行 total_net 与 p03_pb ledger 差 0.0；config pb_anchor/reproduction diff=0 一致 | PASS |
| 2 | TV5_C1.5_W60：1.3753 / 7.48% / −4.19% / 均杠杆1.349 / RegT 0 | 月度重算：sharpe=1.375311、CAGR=7.4780%、MDD=−4.1891%、mean k=1.348773（median 1.4823，range 0.651..1.500）、RegT 违规月=0（need=L+0.5S+0.1F−1 > 0.5L 逐月重数）。舍入后与声称完全一致；vol 3.889%、worst −3.138%、geo_excess 5.337% 等全指标同验通过 | PASS |
| 3 | W'=k×W 过 combined_net（非解析 k×ls）；融资随杠杆；TV5_C1.5≈0 / TV10_C2.5≈1.35% | ① 敞口线性：33 个杠杆 cell 逐月 L'/S'/F'=k·L/S/F（对 BASE，≤1e-10）——权重整体缩放的必要条件成立；② ls_gap=mean\|ls'−k·ls_base\|=8.37e-5/月>0（非解析缩放），gap×12=10.0bp 与 Δturnover×10bp=13.5bp 同量级（差为 carry/(1+net) 分母效应），turnover 4.969 vs base 3.624；③ 融资逐行 =(rf+50/120000)·B，B=max(0, k·(L0+0.15S0+0.1F0)−1) 独立重推 ≤1e-10；④ TV5_C1.5 融资 W60/126/252=0.0123%/0.0140%/0.0117%/年 ≈0；TV10_C2.5=1.3528%/1.1704%/1.2155%（W60≈1.35% 声称吻合） | PASS |
| 4 | be_arith：TV5_C2_W60~3315bp / TV10_C2.5_W60~1740bp；杠杆↑be↓ | 闭式 50+120000·mean(total−rf)/mean(B) 重算：3315.4bp / 1740.3bp（与声称差 <0.5bp）；be 处 mean(total−rf)=0（<1e-12，用落盘 B 独立验证线性关系）；几何 be 独立二分重算全 34 cell 一致（含边界 note：cap1.5 各 cell geo_excess>0_even_at_30000bp、BASE no_borrowing）。主网格 9 组（target×window）cap↑→mean k↑→be↓ 全部单调；spearman(k,be)=−0.979。cap1.5 be 高达 3.1万–8.7万bp 因 mean(B)≈0.006–0.02（k≤1.5 几乎不借款），合理 | PASS |
| 5 | 曲面：W60 普遍优于 W252；cap1.5 RegT 0–2 / cap2+ 77–123 需 PB | 135 曲面值与 grid 完全一致（≤1e-12）。W60>W252：sharpe 8/9、cagr_diff 8/9、mdd 7/9——"普遍"成立；唯一例外 TV10_C1.5（1.3539 vs 1.3596）：target10%/cap1.5 帽恒 binding，W126 与 W252 逐月 k 完全相同，W60 短窗偶发高波动去杠杆所致，可解释。RegT：cap1.5 实测 0–2 ✓；cap2.0/2.5 实测 **74–123**（声称 77–123，下限差 3 月：TV5_C2_W126=74）——minor 表述偏差，"cap2+ 需 PB"实质结论不变。主口径 PB0.15/0.15 全 cell 一致、margin_violation 全 False | PASS（附 minor） |
| 6 | 压力期：2008 OUT_OF_SAMPLE(n=0) 不伪造；2020/2022 杠杆/回撤 | 全部 170 行从 monthly 子窗独立重算（n/mean_k/融资sum·mean/借券/cum/geo_excess/mdd/worst/be）一致 ≤1e-9。2008：34 行均 n_months=0、status=OUT_OF_SAMPLE_books_start_2010、全指标 NaN ✓。2020-02..06（n=5）：BASE k=1.000 cum−0.99% mdd−2.40%；TV5_C1.5_W60 k=1.311 cum−0.97% mdd−2.85% worst−2.14%；TV10_C2.5_W60 k=2.349 cum−2.97% mdd−5.63% worst−4.16%。2022（n=12）：TV5_C1.5_W60 k=1.385 cum+8.84% mdd−0.84%；TV10_C2.5_W60 k=2.419 cum+14.64% mdd−1.59%。杠杆同向放大收益与回撤，压力期融资>0 随杠杆 | PASS |
| 7 | 结论：温和杠杆 TV5_C1.5 同时提 CAGR+夏普（风险缩放非新 alpha） | 点估计成立：Δsharpe=+0.0091、ΔCAGR=+1.23pp 均>0，且为全网格 34 cell sharpe argmax；高于 BASE 夏普的仅 3 个 cap1.5 温和杠杆 cell（TV5_C1.5_W60/W126、TV7.5_C1.5_W60），更高杠杆夏普单调回落（融资拖累）。"风险缩放非新 alpha"证据：敞口严格线性（同 W 缩放）、sigma 与 target/cap/band 无关（7 组同估计器/窗 cell 逐月完全一致→无反馈、无杠杆源）、ls_gap 仅为杠杆变动 10bp 费、k/desired/adjusted 全 33 cell×131 月从落盘 sigma 独立重推一致。**保留意见**：Δsharpe+0.0091 ≪ 夏普标准误≈0.12（131 月），改善不具统计显著性；MDD −3.57%→−4.19%、vol 3.05%→3.89% 同步恶化。严谨表述应为"CAGR 随杠杆放大、夏普近似持平（微升）、风险上升"，与"风险缩放非新 alpha"一致 | PASS（附 caveat） |

## 附加校验（全部 PASS）

- 结构：34 cell（baseline 1 / grid 27 / variant 4 / band 2）× 131 月 = 4454 行；stress 34×5=170；surface 27×5=135；主窗实现月边界 2015-02..2025-12 逐行核对。
- rf：4454 行 rf 与 FF parquet 日度复利实现月值差 ≤9.9e-17；realized_month=形成月标签+1 逐行成立；同一实现月各 cell rf 完全一致（无错配）。
- 账本：13 分项 + total_net 全部 4454 行从 L/S/F/rf/ls_net + config 常数（PB 0.15/0.15/0.10、利差50bp、借券 50/150/350×mix 0.4/0.3/0.3、u=0.02×200bp、基差20bp、三利息开关全开）独立重推，最大差 5.0e-16；resid_identity ≤1e-16；excess/nav 列一致；nav=cumprod 逐 cell 成立；无 PB 保证金违规行。
- warmup：33 个杠杆 cell 前 3 月（2015-01..03 形成）sigma NaN 且 k=1.0；BASE 全 NaN 为设计（k 恒 1）。
- grid 派生列：*_minus_base 4 列与 BASE 差值一致；lev_turnover/buffer_hold_frac（TV5_C1.5_W60 缓冲持有 78.9%）/turnover/financing_drag_bp 等全部重算一致。
- TV10_C1.5_W126 与 W252 全指标逐位相同：帽恒 binding 的合理退化，非复制粘贴错误（W60 不同）。

## 无法独立复算项（禁全量，如实标注）

- sigma 日频代理的构造本身（CRSP 面板 + daily_returns_from_targets）与 proxy_check_INFORMATIONAL（corr=0.9983、vol_ratio=1.0074）：需全量数据，结果级仅能验证其下游一致性（sigma 无反馈、日程重推、warmup），构造正确性依赖 code_audit_a1 系列（已通过）。
- ls_net 数值权威来自 combined_net(books)：结果级以 BASE==p03_pb 逐行差 0.0 + 敞口线性 + ls_gap 量级交叉验证，未从 books 重算。

## 差异记录

1. minor（表述）：cap2+ RegT 违规声称区间 77–123，实测 74–123（TV5_C2_W126=74）。建议后续文档改为 74–123。
2. minor（表述）："W60 普遍优于 W252" 实测 8/9（sharpe），例外 TV10_C1.5 可解释（帽恒 binding）。"普遍"措辞可接受。
3. 统计学 caveat：TV5_C1.5_W60 夏普改善 +0.0091 不显著（SE≈0.12）；结论应强调 CAGR/风险缩放而非夏普提升。
4. 数值差异：无（全部复算 ≤5e-16）。

## 结论

**PASS。** A1 落盘五产物内部一致、与 p03_pb 锚点精确衔接、可由月度序列完全独立重构；2008 压力期如实标注 OUT_OF_SAMPLE 未伪造；融资/盈亏平衡/RegT 诊断/曲面/压力全部复算吻合。"温和杠杆 TV5_C1.5_W60 同时提 CAGR+夏普（风险缩放非新 alpha）"作为样本内点估计成立且机制证据充分，但夏普改善幅度（+0.009）在噪声范围内，采纳时应以"CAGR +1.23pp、MDD 恶化 0.62pp、夏普近似持平"的口径表述。