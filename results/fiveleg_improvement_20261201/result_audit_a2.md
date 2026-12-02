# A2 受约束最小方差 独立结果验收报告

- 验收对象：`results/fiveleg_improvement_20261201/` 之 a2_grid.csv（23 cell）/ a2_monthly.csv（3013 行）/ a2_surface.csv（108 行）/ a2_weights.csv（2882 行）/ a2_config.json。
- 方法：独立复算，不导入生产代码、不跑全量（禁 CRSP 重载）。从 a2_monthly 原始列（ls_net/L/S/F/rf）+ config 常数独立重推 13 账本分项与 total_net（全部 3013 行）、全部 23 cell × val/test/full 指标（夏普 ddof=1 / MDD 含起始净值1 / CAGR / 几何超额 / vol / CVaR / 偏度 / 恢复期等）、rf 另从 `Data/ff_factors_daily.parquet` 日度复利按实现月（形成月+1）独立核对、val 选参重演、配对区块 bootstrap 独立实现（block=6/B=2000/seed=3，全部 46 条 CI）、权重约束/缓冲/重估日程/换手从落盘权重+IV 先验重推。IV_ROLL 与 `p03_pb/p03_stats.csv` + `p03_pb/p03_ledger_monthly.csv`（131 行 × 29 数值列）逐行比对。
- 窗口：131 实现月 2015-02..2025-12（形成月 2015-01-30..2025-11-28，+1 偏移逐行核对通过）；val 71 月 / test 60 月恰好划分。config commit 7563246 == git HEAD。环境 py 3.14.4 / pandas 3.0.3 / numpy 2.4.6（与 config 一致）。
- 容差：内部严判 1e-9（任务容差 1e-3），实际最大偏差 2.0e-14（指标）/ 4.4e-16（账本）/ 1.7e-14（CI）；舍入声称按声称精度核对。
- 复算脚本：`C:\Users\21696\AppData\Local\Temp\alphalab_audit_verify\verify_result_a2.py`，完整输出 `verify_a2_out.txt`（同目录）；腿路径探针 `probe_a2_legs.py`。

## 总体判定：PASS（68/68 项校验通过，0 FAIL）

全部落盘数值可由月度序列与落盘权重独立重构；IV_ROLL 与 p03_pb 锚点逐行差 0.0；bootstrap 种子逐位复现；选参仅 val 证实。**关键结论成立**，但"显著胜 iv"须限定为**夏普（风险调整后）口径**：改善完全来自波动率下降，绝对超额收益反而更低（见第 7 项与保留意见）。

## 逐项复算结果（对应任务 7 项）

| # | 验收项 | 复算 vs 落盘 | 判定 |
|---|--------|--------------|------|
| 1 | IV_ROLL 基准 full 1.3662 / test 1.8678（=p03_pb 锚点） | 月度重算 full=1.366248、test=1.867812、val=0.879111（√12·mean(e)/std(e,ddof=1)，实现月 rf）。full/cagr/mdd/ls 夏普与 p03_pb stats 差 0.0；131 行 × 29 数值列与 p03_pb ledger 逐行差 0.0；test 1.867812 另从 p03_pb ledger 独立重算证实。p03_pb 用生产 rolling_alloc → iv 复刻获传递性验证。config reproduction diff=0/pass=true 一致 | PASS |
| 2 | 选中 MV_D0.25_M0.25：val 0.9562 / test 2.1165 / full 1.5092 / MDD −2.33% | 月度重算 val=0.956167、test=2.116522、full=1.509229、mdd_full=−0.023287（−2.33%，含起始净值1；mdd_val=−2.33% / mdd_test=−1.74%）。全部 23 cell 全指标重算最大差 2.0e-14。舍入后与声称完全一致 | PASS |
| 3 | test CI [+0.0117,+0.4363] 排除 0；ΔSharpe=+0.2487；种子复现 | 独立实现配对区块 bootstrap（同一重抽索引作用两条总资本 rf 超额序列，seed=3/block=6/B=2000）：选中 test CI=[0.011697, 0.191553, 0.436255]，lo>0 排除 0；全部 23 cell × test/full 共 46 条 CI 与落盘最大差 1.7e-14（种子逐位复现）；IV_ROLL 自比 CI=0。Δtest=2.116522−1.867812=+0.248710 ✓；grid 差值列一致。full 参考 CI=[0.005757, 0.156019, 0.324453]（lo>0，标注 MIXED/REFERENCE 仅参考）✓ | PASS |
| 4 | 参数平台：MV_D*_M0.25 test~2.116 稳定；M0.5 test 更高但 CI 跨零 | M0.25 × δ{0.25,0.5,0.75,1.0} test={2.116522, 2.116264, 2.116264, 2.116264}，极差 0.000258 → 平台成立。δ0.5/0.75/1.0 权重**逐位相同**（max\|Δw\|=2.2e-16，紧约束退化实证）；δ0.25 vs 0.5 max\|Δw\|=0.0109。M0.5 四 δ test=2.288–2.312 均更高，但 CI_lo=−0.078..−0.032 全部跨零 ✓ | PASS |
| 5 | 权重约束 75–125% / 和=1；缓冲效应 VAR_BUF0.00≈MV | 22 cell 权重和=1（max 偏差 4.4e-16）、long-only（min_w=0.0313）。约束核对（先验=落盘 IV_ROLL 权重，VAR_EQUAL 用等权先验）：adjusted 重估月对**当期**先验严格 ∈[0.75,1.25]（max viol 1.1e-16）；缓冲持有月对最近采纳月先验严格在带内、对当月先验绝对越界 ≤buffer=0.01（比值范围 0.676–1.261，见保留意见 M2）。重估日程（首月+每6月，n_reest=22；REEST12=11）/hold_frac=6/22=0.2727/非重估月持有不变/换手（MV 0.0497 < IV 0.0633）全部重算一致。VAR_BUF0.00 test=2.115210 ≈ 参考点 MV_D0.5_M0.25 test=2.116264（Δ=−0.0011，缓冲效应小）；BUF0.02=2.110307 ✓ | PASS（附 M2 限定） |
| 6 | val/test 切分（val 2015–2020 选参 / test 2021–2025 冻结）；伪 OOS 标注 | val 71 月（2015-02..2020-12）/ test 60 月（2021-01..2025-12）恰好划分主窗，无重叠无缺口；realized=formation+1 逐行成立。独立重演选参：12 主网格 cell val 夏普 argmax（平手 δ大/m小）= MV_D0.25_M0.25（唯一最大 0.956167 > 0.955053），selected 唯一；test argmax=MV_D0.5_M0.5 ≠ 选中 → 选参确未用 test。变体/对照/IS 锚点不参与（family 限定）。config pseudo_oos（2015–2025 开发历史/伪OOS，新月份只开封一次）、sharpe_full_MIXED / ci_full_REFERENCE、iv_full_anchor 前视标注、old_vs_new 不可比标注齐全；IV_FULL_IS=anchor_is 未选中 | PASS |
| 7 | 结论：新口径下显著胜 iv（test CI 排除 0）；改善来自风险模型+约束+缓冲非新 alpha | **夏普口径成立**：Δtest=+0.2487，CI[+0.0117,+0.4363] 排除 0。**但改善完全是降风险**：test 年化波动 2.68% vs IV 3.37%（−20.6%），月均超额 0.473% vs 0.525%（年化 5.67% vs 6.30%，**更低**）；2021–2025 五年逐年 MV 均值均低于 IV、波动均低于 IV（0/5 年均值胜）；test 超额 CAGR 差 5.97pp vs 6.63pp（牺牲 ~0.66pp/年）；MDD full −3.57%→−2.33%。val 窗同为降波动驱动（std 0.637% vs 0.736%，均值略低）。归因证实且可加严：同腿同 books（IV_ROLL ls 路径==p03_pb 逐行 0.0），仅配权变化；22 个重估月中 12 月 ≥4/5 权重钉边界、54.4% 权重月钉边界、δ≥0.5 权重逐位相同 → 协方差信息使用有限，改善主要来自 **iv 先验紧约束带 + 少量协方差倾斜 + 缓冲**，非新 alpha、亦非更高收益 | PASS（附精确表述） |

## 附加校验（全部 PASS）

- 结构：grid 23 cell（对照3+主网格12+变体8）；monthly 23×131=3013；surface 12×3×3=108 与 grid 对应列差 0.0；weights 22×131=2882（IV_FULL_IS 不落权重）；monthly w_ 列与 weights 文件差 0.0。
- rf：3013 行 rf 与 FF parquet 日度复利实现月值差 ≤9.9e-17；同实现月各 cell rf 完全一致（无错配）。
- 账本：PB 15/15/10、利差50bp、借券 50/150/350×mix 0.4/0.3/0.3、u=0.02×200bp、基差20bp、三利息开关全开——13 分项+total_net 全部 3013 行独立重推最大差 4.4e-16；margin_violation 全 False（B≤cap 逐行）；resid_identity/cash/equity ≤2.2e-16；resid_margin_req=cap−B≥0；excess/nav 列一致（nav=cumprod 逐 cell）。
- 日志数值：VAR_REEST12 val 1.0040 / test 2.1730 / CI[0.0357,0.4852] / full 1.565 / mdd −2.33% / wto 0.0416 全部吻合（只报不选，未参与选参）。
- ESTIMATE 标注齐全（short_mix/不可借/惩罚/基差/利差/期货保证金）；所有 cell 同资本配置 → 相对比较内部一致。

## 无法独立复算项（禁全量，如实标注）

- **ls_net/books 构造**（CRSP 全量面板 + combined_net）：结果级以 IV_ROLL==p03_pb 逐行差 0.0（29 列）+ sharpe_ls_full==p03 pure_ls（0.987136）交叉验证；MV 各 cell 的 ls_net 未从 books 重算，依赖 code_audit_a2 系列（已通过）。
- **协方差估计与最小方差权重本身**：修正腿收益未落盘（`results/combo_legs.csv` 已陈旧——本审计独立探针证实其 IV 复刻与落盘权重 max 差 0.030，与 RESEARCH_LOG"陈旧禁用"记录一致），无法从腿收益重推权重。已做替代验证：和=1/long-only/先验带/缓冲语义/日程/换手全部结构核对通过；求解器正确性与 PIT 依赖 code_audit_a2_review（SLSQP 交叉 108 例 worst 4.2e-8、未来扰动探针、50 测试全过）。
- **iv 复刻 vs 生产 rolling_alloc 逐位对账**（run_full 内 atol=0）：未重跑；经 p03_pb（生产 rolling_alloc 生成）逐行差 0.0 传递性证实。

## 保留意见与 minor 发现（不阻塞验收）

- **M1（表述精确化，最重要）**："显著胜 iv"仅在**夏普口径**成立。绝对超额收益更低（test 年化 5.67% vs 6.30%，五年逐年皆然），超额 CAGR 牺牲 ~0.66pp/年。严谨表述＝"受约束最小方差以 ~21% 降波动换取夏普显著提升（CI 排除 0），代价是绝对超额收益小幅下降；是风险改善而非收益增强/新 alpha"。RESEARCH_LOG"改善来自风险模型+约束非新 alpha"方向正确，建议补"绝对收益略降"一句。
- **M2（约束语义限定）**：75–125% 带在**重估采纳月对当期先验**严格成立；缓冲持有月权重可对**当月**先验越带（选中 cell 比值 0.676–1.261，绝对越界 ≤0.01=buffer，131 月中少数月）。config buffer_semantics 已如实披露，"权重约束满足"声称需带此限定。
- **M3（统计强度）**：CI 下限 +0.0117 贴近 0；bootstrap 中位数 0.1916 < 点估 0.2487（区块重抽偏倚，判读用分位数）；test 仅 60 月 / 10 个有效区块；CI 未含 12 格 val 选参的多重性修正（test 冻结缓解但未消除）。显著性为" borderline 但排除 0"，与声称一致，不宜夸大。
- **M4（口径巧合）**：新 Δtest +0.2487 ≈ 旧实验 +0.248 为数值巧合；旧为 mean/std 净夏普差（无 rf/旧成交腿/全窗伪OOS/iloc[:k−1]），config old_vs_new 已标"不可直接比较"。"旧实验大致确认"只能作方向性旁证。
- **M5（换手口径，信息级）**：weight_turnover_annual 首窗月经 pandas sum skipna 计 0 且入 131 月分母（建仓不计）；全 cell 一致，复算吻合。code_audit P2-4"首有效月为 NaN"措辞略不精确（实为 0），无实质影响。
- **伪 OOS**：2015–2025 整体为开发历史，val/test 切分在其内部；真正 OOS 只待新月份一次性开封（预注册§7，config 已标注）。
- **ESTIMATE 依赖**：short_mix/不可借/基差/利差为估计值，影响绝对水平；IV 与 MV 同配置，相对比较不受损。

## 结论

**PASS（68/68）**。A2 落盘产物数值全部可独立重构（最大偏差 2e-14 量级，远优于 1e-3 容差），锚点/选参/CI/约束/切分/标注逐项核实。关键结论**成立**：新口径（总资本 rf 超额标准夏普、修正腿、val 选参 test 冻结）下，受约束最小方差 MV_D0.25_M0.25 相对滚动 iv 的 test 夏普改善 +0.2487 显著（配对区块 bootstrap CI[+0.0117,+0.4363] 排除 0，种子逐位复现）；改善来源为风险模型+紧约束+缓冲（降波动 ~21%、MDD 改善），**非新 alpha，亦非更高绝对收益**（M1 精确表述）。2015–2025 仍属伪 OOS，采纳级别建议维持"可复现候选/预注册挑战者"，待真正新月份确认。