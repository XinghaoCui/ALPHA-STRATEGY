# F-H03 small 保长缩空变体：独立结果验收

验收日期：2026-12-03  
范围：`f_h03_small_split.py`、`h03_variants.csv`、`h03_gamma.csv`、`h03_fiveleg.csv`、`h03_config.json`、`h03_bootstrap.csv`、`h03_subperiod.csv`、`code_audit_f_h03.md`、`code_audit_f_h03_review2.md`。  
方法：在临时目录独立复算，未调用 `b4.series_metrics`、`b4.capital_metrics`、`p01.stats_block` 或 `c1.paired_block_bootstrap`；仅从 `Data/ff_factors_daily.parquet` 直读 `mkt` 复算 β。未运行 CRSP，未修改生产代码或结果文件。本会话无 Agent 下派工具，故为主对话自审加临时独立脚本，未冒充委派。

## 1. 总裁决

**主表复算通过；策略采纳不通过。未发现 P0 计算错误，但有 3 个 P1 级统计/披露缺口和 3 个 P2 级验收边界。**

- base、fixed05、dynamic 的 PB 实测 mix 夏普、CAGR、MDD、β 均独立复现，最大绝对差约 `1.0e-14`。
- split→production、γ 公式、measured mix 与 P03 资本重映射未发现公式错误；`test_f_h03` 14/14、dry-run 均通过。
- fixed05 点估优于 base，但配对 CI 含 0；做事后 β 中性诊断后，其 `+0.1243` 夏普变为约 `−0.1452`，当前改善很可能主要来自新增市场敞口，而非已证净 alpha。
- dynamic 无 timing 增量，最新第三段反号更严重，明确不采纳。
- fixed05 只能保留为“成本/风险机制候选”，不能作为正式策略采纳。

## 2. 独立复算对照

口径：`excess = total_net − 实现月 rf`；夏普为 `√12·mean(excess)/std(excess, ddof=1)`；CAGR/MDD 由 `total_net` 复利；β 为 `cov(total_net, mkt)/var(mkt)`，`ddof=0`。

| 变体 | n | PB Sharpe | CAGR | MDD | β | 年化波动 | 月均超额 |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 131 | 1.3034471087 | 6.0424% | −3.7404% | −0.0055484 | 3.0438% | 0.3259% |
| fixed05 | 131 | 1.4277456363 | 6.1917% | −2.9820% | +0.0615479 | 2.8553% | 0.3373% |
| dynamic | 131 | 1.3671668428 | 5.9906% | −3.9778% | +0.0149017 | 2.8487% | 0.3214% |

- 对 `h03_variants.csv` 的 `fiveleg_cap_PB_measured` 行，Sharpe/CAGR/MDD/β/波动最大差分别约 `1.0e-14 / 4.4e-16 / 2.4e-16 / 6.8e-17 / 1.1e-16`。
- `h03_fiveleg.csv` 的 `excess = total_net − rf` 最大残差 `1.01e-16`；形成月 +1 与实现月逐行匹配；三变体 rf 完全一致。
- base 的逐月 `total_net` 和汇总指标与 C1 `base5/measured/PB` 完全一致（最大差 0），排除 H03 接入后基线漂移。

## 3. Identity、每侧 $1 与自然月恒等

- `f_h03_small_split.py:53-77` 对 `target/end_value/gross/internal_cost/internal_turnover/overnight_carry` 做线性合并；`:80-125` 检查索引、NaN mask、有限性、clock，并以 `check_natural=True` 对照自然月 `net/cost/turnover`。
- 全量 config 记录 `split_identity_maxdiff=1.235e-15`；12 组资本账本 reconciliation 的最大 identity/cash/equity 残差不超过 `2.22e-16`，均为 131 月、0 次保证金违规（`h03_config.json:69-165`）。
- 独立非零玩具探针（含非零 cost/carry/turnover）得到：γ=1 时 target/end_value/gross/carry/cost/turnover 及自然月 net/cost/turnover 最大差均为 0；γ=0.5 时长侧不变、短侧各分量精确减半。
- `fiveleg_variant_utils.py:19-50` 的多头权重和为 `+1`、空头权重和为 `−1`，每侧 $1 名义成立。C1 实测 small 单独短仓名义约 0.9921，是成交/宇宙实现值，不与目标侧 $1 矛盾。
- 边界：当前 CSV 未导出原始 books 和逐月 P03 分项；在禁跑 CRSP 下，无法从原始行情独立重放全量 split。现有证据是“生产闸门 + 配置残差 + 独立玩具恒等 + base 与 C1 逐月精确一致”，不是完整 raw-book 重放。

## 4. γ 因果、统计与借券情景

- `f_h03_small_split.py:128-138` 使用 `short_net.shift(2)`、12 月滚动均值、expanding baseline、加号、`clip([0.5,1])`，并在 recent/baseline 无效或 baseline 近零时回退 1。
- 独立公式与 `h03_gamma.csv` 最大差 `2.66e-15`；扰动合成序列第 20 项后，γ 前 22 项不变，首个变化恰在第 22 项，符合 `shift(2)`。缺失/Inf 探针全部有限且落在 `[0.5,1]`。
- 加号方向正确：正 baseline 下 recent 恶化会使 γ<1；负 baseline 下 recent 更负也使 γ<1。
- `mean=0.77595`、`min=0.5`、`50.0% 月份<1`、`40.604% 触底0.5` 对 **2001-02至2025-11的298个月γ全历史** 属实。但对应绩效窗的131个月为：mean `0.78699`、`48.855%<1`、`38.168% 触底`。主表 `gamma_mean` 取全γ序列（`f_h03_small_split.py:249`），并非绩效窗统计，标签不够清晰。
- 借券年率 `2.779729%` 来自 C1 全窗实测市值档估计，config 明确标注 `FROZEN FULL-WINDOW C1 SCENARIO, NOT PIT`（`h03_config.json:9-10`）。它会改变早期 γ，因此只能称“条件于冻结全窗借券参数的时序因果”，不能称所有输入严格 PIT。

## 5. P03 measured mix 与资本口径

- `f_h03_small_split.py:246-248` 先用压缩后的 `hold` 计算 exposure，再调用 `measured_short_mix` 和 `attach_measured_mix`；后者硬对账净空头 S 与 mix 合计（`c1_capital_efficient.py:153-255`）。因此 short mix、保证金、融资和借券均按实际目标重算，没有沿用静态 base mix。
- 独立跨腿净额探针：γ=1 时 `L=1/S=2`、mix_small=0.5、mix_mid=0.5；γ=0.5 时 `L=1/S=1.5`、mix_small=1/3、mix_mid=2/3。PB 借款由 0.3000 降至 0.2250，自由现金约 0；借券费、融资费和总收益与独立公式差 0。
- base 的 measured mean mix 为 large `0.2613`、mid `0.3386`、small `0.4001`，加权借券率约 `203.89bp`，高于 uniform 的 `170bp`。因此 PB 夏普从 uniform `1.36625` 降至 measured `1.30345`（`−0.06280`）方向合理，且与 C1 精确一致。
- 纯 P&L 行标为 `pure_pnl_DIAGNOSTIC`，标准夏普列为空；正式行使用 P03 `total_net − rf`。没有把纯多空 P&L 当资本净 alpha，也没有重复减 rf 或重复扣借券。
- 仍需注意：CSV 单独流转时不含 NOT PIT/借券情景列，必须与 `h03_config.json` 捆绑发布。

## 6. β 专项：fixed05 的改善主要来自哪里

事后诊断方法：`adjusted_total = total_net − (β_variant − β_base)·mkt`，再减 rf 计算夏普。该方法使用全样本实现 β，且未计期货保证金、展期、融资，故只能作否证诊断，不是可交易 β 中性回测。

| 变体 | Δβ vs base | 未调整 ΔSharpe | β中性诊断 Sharpe | β中性 ΔSharpe |
|---|---:|---:|---:|---:|
| fixed05 | +0.06710 | +0.12430 | 1.15828 | −0.14517 |
| dynamic | +0.02045 | +0.06372 | 1.26771 | −0.03574 |

- fixed05 的正向 β 敞口足以解释其全部点估改善；β 中性后 CAGR 也从 6.1917% 降至约 5.1904%，低于 base 6.0424%。
- dynamic 的 β 增量较小，但月均超额更低（0.3214% vs fixed05 0.3373%）、MDD 更差（−3.9778% vs −2.9820%）；其波动与 fixed05 几乎相同，故更差主要不是波动，而是收益路径/timing 噪声。
- fixed05 相对 dynamic 的未调整 ΔSharpe 为 `+0.06058`，但配对 CI `[−0.13467,+0.24411]` 含 0；β 中性后 fixed05 反而比 dynamic 低约 `0.10943`。不能声称 fixed05 已证明优于 dynamic。

## 7. CI、子期、滚动与“稳健改善”

### Bootstrap

独立 12 月圆块、2000 次、种子 20261202 复现：

- fixed05 ΔSharpe `[−0.18066,+0.45925]`；dynamic `[−0.14444,+0.33311]`，均含 0。
- fixed05−dynamic ΔSharpe `[−0.13467,+0.24411]`，也含 0。
- 按 `total_net` 正确重算的 CAGR 差 CI：fixed05 `+0.1493pp`，CI `[−0.7458pp,+1.0613pp]`；dynamic `−0.0518pp`，CI `[−0.7398pp,+0.6978pp]`；fixed05−dynamic `+0.2011pp`，CI `[−0.1668pp,+0.6111pp]`，均含 0。

**P1：`h03_bootstrap.csv` 的 `d_cagr` 实际是“超额收益序列的几何 CAGR 差”，不是主表 `total_net` CAGR 差。** 例如 fixed05 为 0.00145884，而主表 total CAGR 差为 0.00149336。两者数值接近但口径不同，必须改名或重算；结论均为不显著。

### 子期窗口错误

`f_h03_analysis.py:45` 用 `Timestamp(e+"-01")+MonthEnd(0)` 作为结束上界，得到当月 `00:00`，而实现月时间戳为 `23:59:59.999999`，导致每个结束月都被排除。

| 窗口 | shipped n | 正确 n | shipped fixed/dynamic ΔSharpe | 正确 fixed/dynamic ΔSharpe |
|---|---:|---:|---:|---:|
| full | 130 | 131 | +0.1250 / +0.0640 | +0.1243 / +0.0637 |
| early 2015-2019 | 58 | 59 | +0.3698 / +0.1921 | +0.4082 / +0.1721 |
| late 2020-2025 | 71 | 72 | +0.0732 / +0.0155 | +0.0715 / +0.0153 |
| third1 | 40 | 41 | +0.4523 / +0.2371 | +0.4576 / +0.2462 |
| third2 | 38 | 39 | +0.2200 / +0.2391 | +0.1999 / +0.2205 |
| third3 | 50 | 51 | −0.0581 / −0.1835 | −0.0571 / −0.1825 |

**P1：`h03_subperiod.csv` 全部少算结束月，full 行甚至不与主表同窗。** 修正后 third3 反号不变，故“最新段反号”不是边界伪影，确实推翻“跨期稳健改善”的表述。

### 滚动36月

- 96 个窗口：fixed05 对 base 正号 `72.9%`、中位 `+0.1704`；dynamic 正号 `69.8%`、中位 `+0.1582`。
- fixed05−dynamic 仅 `54.2%` 窗口为正、中位 `+0.0064`，进一步说明 fixed05 的点估优势不稳定。
- 截至 2025-12 的最新36月：fixed05−base `+0.1691`，dynamic−base `−0.0824`，fixed05−dynamic `+0.2516`。即 third3 两者皆负，但最新36月 fixed05 已转正、dynamic 仍负。

结论：滚动多数为正不能覆盖第三段反号；它不“统计推翻”全样本点估，但足以否决“稳健改善”和正式采纳。

## 8. 诚实性与残留验收项

- 未发现把纯 P&L 当资本净 alpha；未发现把点估当显著。RESEARCH_LOG 已明确 CI 含 0、不采纳。
- 长偏、β 未另对冲、借券全窗非 PIT、2015-2025 为开发历史均已披露；但 CSV 单独发布仍缺情景标签。
- **P1：预注册要求的随机打乱、size-only 安慰剂仍未实现**，固定砍半与动态 timing 的区分不完整。
- **P2：γ 汇总统计未标窗口**；全历史 mean 0.776/触底40.6%与绩效窗 mean0.787/触底38.2%并存，易误读。
- **P2：输出 schema 不足**；缺逐月 P03 分项、exposure、mix、weights 和原始 books，限制独立恒等重放。
- 借券、融资、保证金、不可借惩罚、展期仍含 ESTIMATE；无独立新样本，且试验多重比较未校正。

## 9. 采纳建议与下一步

- **fixed05：不采纳。** 可保留为成本/风险机制候选，但必须补 β 中性对照；当前证据显示正向 β 是主要改善来源。
- **dynamic：不采纳。** 50% 月份在切换、40.6% 全历史触底，timing 未提供增量，第三段反号更重；除非获得逐时点可借数据与独立样本，否则停止扩展。
- **β中性 fixed05 是否值得做：值得做一次否证实验，但不值得作为主推。** 应使用真实 P03 期货覆盖层，冻结事前对冲规则，计入期货保证金、展期、融资与实测借券 mix；同时输出 corrected subperiod、fixed−dynamic 配对 CI、滚动和安慰剂。当前事后诊断已给出负结果先验，若真实资本账本仍不改善，应终止该方向。
- 正式引用前必须：修正 `h03_subperiod.csv` 的结束月；明确 bootstrap CAGR 口径；补 γ 统计窗口和 CSV NOT PIT 标签；导出逐月资本分项/敞口/mix/weights。

## 10. 零修改与验证

- 9 个验收对象前后 SHA-256 全部一致；生产代码 `f_h03_small_split.py` 为 `a93764d444b22dfc368d1dac1c3521b556366f2d245a7c435085b9a1b83d9230`。
- 相关依赖（`exp_combo_methods.py`、`holdings_ledger.py`、`b4_quality_core.py`、`p03_capital_ledger.py`、`c1_capital_efficient.py`、`p01_baseline.py`、`fiveleg_variant_utils.py`、测试、预注册、memo、C1 borrow）前后哈希亦一致。
- `py -3.14 -B -m unittest test_f_h03 -v`：14/14 OK；`py -3.14 -B f_h03_small_split.py --dry-run`：通过。
- 独立脚本与输出位于 `C:\Users\21696\AppData\Local\Temp\alphalab_audit_verify\`；本次唯一项目内写入为本报告。
