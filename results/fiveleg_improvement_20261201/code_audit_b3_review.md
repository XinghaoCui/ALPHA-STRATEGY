# B3 独立代码审查报告（code_audit_b3_review.md）

审查者：独立子智能体（未参与编写）　日期：2026-12-02　HEAD：7563246
对象：`b3_crash_control.py` + `test_b3.py` + `code_audit_b3.md`
方法：逐行核读生产参照链 + 独立合成证伪探针（`Temp/alphalab_audit_verify/b3_review_probe.py`）+ 复跑 test_b3/dry-run/变异探针。只读，未改任何研究/生产文件，未跑全量。

## 裁决：**通过（可跑全量）** — 无 P0 / 无 P1；5 项 P2（记录后可跑，不阻断）

预注册 §6：P0/P1 阻止回测，P2 记录后可跑。本轮未发现未来函数/标签穿越/错误成交时点/收益现金重复计算/口径混用/维度错位。base 恒等硬闸门、资本化口径分离、缩放恒等、PIT 均经独立探针证实。

---

## 一、逐项核验（9 项，file:line + 判定）

### 1. 市场状态 PIT — **PASS（无 P0/P1）**
- `market_signals` b3:188-207：每形成日 `hist = mk.loc[:t]`（:200）→ `.tail(21/63)`，std ddof=1·√252；trend21 `(1+hist.tail(21)).prod()−1`；vol_spike=v21/v63。窗不足→NaN。仅≤t。
- `short_leg_beta` b3:210-242：空腿名取 `base_targets[t]` 负权（形成日≤t 已定），`ret.loc[:t].tail(window)`（:229）+ `mk.loc[:t]`（:230），cov/var ddof=1。仅≤t。
- `market_breadth` b3:245-264：`ret.loc[:t].tail(window)`（:254），信息项不驱动变体。
- run_full 信号源 `mk_daily = d.ff["mktrf"].reindex(d.close.index).fillna(0.0)`（b3:1166），与生产 `_delayed_market`（ecm:94）同源同约定。
- **独立探针 E**（真实感 300 日×4 股面板，非玩具）：未来 mktrf +0.4 / 未来收益 +0.3 → 过去 signals/short_beta 逐位不变（atol 1e-12）；直接值断言 vol63[t]==std(mk≤t.tail63) 通过。
- 变异①全样本 market_signals、⑧全样本 short_beta 均 CAUGHT（复跑 8/8）。
- 缩放 s(t) 为 signals 纯函数 → PIT 传递。成交 next_close 首收益 t+2（test:494），s(t) 作用于 t→t+1 持有期，无前视。

### 2. 缩放机制 — **PASS（无 P0/P1）**
- **whole-core 恒等**：`scale_book_whole`（b3:339-354）vs `scaled_core(raw, lev·s, …)`（holdings_ledger:177-203）。数学恒等因 |l·s|=|l||s| 且各字段线性。**独立探针 A**：8 月随机账本 + **时变 s∈[0.5,1.5]** + 随机 lev/β/market/carry/internal_cost/turnover → gross/carry/target/end_value/internal_cost/internal_turnover 最大差 ~1e-16（<1e-12）；**探针 A2**：下游 `combined_net` 也逐位恒等（6.9e-18）。美元中性（Σ股票=0）+ 期货同比例保持（test:355）。
- **short-leg**：`scale_short_targets`（b3:321-336）`mask=new<0` 只缩负权，多头不动，净多=1−s（test:396）。`rebuild_core_scaled`（b3:396-412）与生产 core 构造（ecm:232-245）逐行同口径：raw→gross(cost=0)→`hedge_series`(β past-only shift(1)，pm:103-110)→`daily_returns_from_targets`(lag=1)→`realized_vol_past`→lev→`scaled_core`。β 对净多账本重估自适应。
- **探针 D**：空腿缩 0.5 → 账本 β 由 −1.43 升至 −0.59（净多上升），hedge_series 重估生效。机制正确。
- ⚠️ 见 P2-5：「升对冲」方向为数据依赖（探针 D 中正则高β空腿动量设置下，降空腿使 β 负值减小→多头期货对冲**下降**而非上升）。代码机制（β重估）正确，方向属实证/裁决项。

### 3. 温和界 — **PASS**
- `crash_scale`（b3:270-283）：s=clip(1+SHRINK·((1−SENS·dev)−1), LO, HI)=clip(1−0.25·dev, 0.5, 1.5)；`s.where(dev.notna(),1.0)`（:283）NaN→中性1。SENS=SHRINK=0.5（有效0.25），LO=0.5/HI=1.5（b3:161-162）。
- 手算8点（dev 0/1/2/4/−1/−2/−4/NaN→1/.75/.5/.5/1.25/1.5/1.5/1）test:51 + dry-run 独立 numpy 复核通过。界>0 非二元清仓（test:65）；向先验1收缩（dev=0→1）；单调递减；坏界/坏shrink raise（test:96）。变异②no-op③去clip④忽略shrink 均 CAUGHT。

### 4. 资本化口径 — **PASS（无 P0/P1；P2-1 见下）**
- **纯P&L诊断**：`series_metrics`（b3:429-444）取 `sm["sharpe_mean_std_DEPRECATED"]`→`sharpe_pure_pnl_DIAGNOSTIC`（:443），**不减rf**。独立探针确认输出键={n_months,port_cagr,vol_annual,mdd,cvar95,cvar99,worst_month,sharpe_pure_pnl_DIAGNOSTIC}，**无 STANDARD / rf_cagr**。
- **正式rf超额**：`capital_metrics`（b3:447-454）仅 fiveleg_cap_PB/regT 行，`stats_block(total_net, rf)`→sharpe_rf_excess_STANDARD=√12·mean(total_net−rf)/std(ddof=1)（p01:180）。
- **rf 一次入账**：p03 `total_net`=ls_net+现金/proceeds/保证金利息−融资/缺口利差/借券/不可借/基差（p03:236-238）；`excess_total=total_net−rf`（p03:351）。**探针 C**：dollar-neutral 手算 total_net/excess 逐位吻合；**d(excess)/d(rf)=−0.25=净现金池−1**（证 rf 恰入账一次，无重复）。warn 缺口完整 rf+spread（p03:225-226，审计P1-3修复，本层只读复用）。
- **PB raise 优雅无效**：`safe_build_ledger`（b3:494-507）保证金违规→ok=False/led=None 不中止；`invalid_capital_rows` NaN+INVALID+n_margin_violations=−1。test:693 实证 L=S=5 触发 PB need4.75>cap4.25→ok=False。非保证金错误（rf缺失）照常raise（test:705）。
- 经济反例：资本化Sharpe≠纯P&L机械减rf（test:551，dry-run 断言差>1e-9）；变异⑦机械减rf CAUGHT。
- base 五腿 vs p01 软校验显式标 `TRANSITIONAL`（b3:1371），同口径（p01 过渡纯多空−rf）诊断对账，非正式指标，不违 P1-1。

### 5. base 恒等硬闸门 — **PASS**
- `crosscheck_replica`（b3:457-472）：完整索引相等 + NaN位置相等 + 非空共同有限样本 + 有限最大差<tol（`not np.isfinite(diff)` 守卫空真）。与审计修复 rp2/b4 同模式。
- run_full：realized_vol 复刻 vs 生产 `<1e-12`（b3:1150）；重构 base core 自然月 net vs `build_legs(books=True)` 生产 `<1e-10`（b3:1157）。`realized_vol_past`（b3:361-371）与 `momentum_targetvol.realized_vol`（mt:110-120）逐行同公式（loc[:t].tail(window).std()·√252, min_obs=60, ddof=1）。
- **探针 F** + 证伪：注入 1e-6 值差→闸门 raise（PASS）；NaN位置错位→raise；全NaN→raise。各变体 core 指数一致硬校验（b3:1241）。

### 6. 崩溃窗 — **PASS**
- `crash_window_stats`（b3:475-491）：反弹窗实现月 2009-03..12 / 2020-04..12（b3:173-174），worst/CVaR95/99/mean/n；无覆盖→NaN+n=0。`window_mask` Period 比较（b3:418-426）避免 December 纳秒末边界剔末月（test:572）。
- **core 全窗**（b3:1199 window=(None,None)）：生产 core 历史从 **2004-01** 起（核 b4/rp2_core_monthly.csv 首行），**覆盖 2009 崩溃窗**→2009 改善可评估。
- **五腿主窗** 2015-02..2025-12（131月，b3:138-139）：capital sub 已窗切（b3:1317-1318）→2009 n=0 NaN、仅 2020 有值，如实报 n。与 doc §3 一致。CVaR99 在10月窗尾部~1月噪声大（报n，裁决项）。

### 7. 与现有 target-vol 区别 — **PASS（如实披露）**
- 叠加非替换：whole-core l_eff=lev_targetvol·s_vol（b3:1194-1195）；short-leg 重建后仍过同一 target-vol(12%,cap1.5,126日)+β对冲。生产 target-vol 用 core 自身126日波动（滞后），B3 用 mktrf 市场状态（领先）。
- 重叠如实披露：doc §11 限制①「市场波动与core波动相关，whole-core vol缩放与target-vol部分重叠（领先vs滞后是区别，净增量是实证问题）」+ config `target_vol_distinction`（b3:812）+ NEEDS_ADJUDICATION mechanism（b3:763）。

### 8. 测试质量 — **PASS（P2-2/P2-4 见下）**
- 复跑 `py -3.14 -B test_b3.py` → **Ran 75 tests, OK**（退出0）。dry-run（临时outdir）→ **ALL PASS**（退出0）。变异探针复跑 → **8/8 CAUGHT**（退出0）。
- 手算缩放/收缩/clip 独立 numpy 复核（dry-run step1）；deviation 手算（vol1/trend2/crowd1.5）；whole-core 手算 .0144；空腿手算净多.4；core gross base t2−.055→short−.035；资本化手算+经济反例；崩溃窗手算；next_close t+2。空真防护：crosscheck 非空守卫、mild_bounds min>0、PIT notna().any()。

### 9. 裁决项 — **PASS（全部 NEEDS_ADJUDICATION 标注）**
- `_needs_adjudication`（b3:747-772）+ config 同步：缩放函数形式/敏感度、温和界、固定先验参考水平（VOL_REF.16/TREND_REF.10/BETA_REF1.0/SPIKE_REF1.0）、deviation组合形式、信号窗口、short_beta代理、breadth可选（**平均相关性未实现，需裁决** b3:761-762）、机制重叠、资本配置、崩溃窗。未扫参（只测机制），符合预注册§8粗网格先行。

---

## 二、P2 发现（记录后可跑，不阻断）

### P2-1　safe_build_ledger 错误分类 fragility（潜在，实际不可达）
- 证据：b3:505 `if "margin" in msg or "violation" in msg`。p03 对账失败 RuntimeError 消息 `f"P0-3 reconciliation FAILED: {hard}"`（p03:367）中 hard dict 含键 `n_margin_violations`→消息含子串"margin"。
- **探针 B/B2 实证**：该对账失败消息会被 safe_build_ledger 误判 ok=False（吞掉），而非 doc §3 声称的「对账失败照常raise」。
- **可达性 B3**：200 组随机有限输入下对账残差 max 4.4e-16（≪tol 1e-10），残差为代数恒等式（resid_identity/cash/equity≡0）；非有限输入先被 `ledger_month` isfinite 守卫以干净消息（"ls_net must be finite"，无margin）raise→正确re-raise。故误分类路径**有限输入下不可达**。config-validate 错误（含"margin"）亦因 b3:1263 预校验而不可达。
- 判定：P2（潜在 fragility + doc 过度声称）。实际可达路径行为正确（真保证金违规正确捕获、rf缺失/非有限正确re-raise）。建议（可选）：匹配特定前缀（"reg t margin violation"/"margin violations present"）或 p03 抛专用异常类型，勿用裸"margin"子串。

### P2-2　审查包测试计数陈旧
- `code_audit_b3.md` §2 表（:28）「新增合成单元测试（71 例）」，但实测/§1（:7）/§10（:114）均 **75**。陈旧计数，宜统一为75。

### P2-3　审查包 rebuild 次数描述与代码不符
- `code_audit_b3.md` §8（:100）「short-leg 重建 2 次（trend/crowd）+ combo 复用 trend 重建」。实际 `rebuild_core_scaled` 单调用点（b3:1188）在 VARIANTS 循环内，trend_short/crowd_short/combo 各触发一次→**3 次重建，无复用**（combo s_short 与 trend 同，结果相同但重算）。轻微冗余计算+doc 不准，无正确性影响。

### P2-4　rebuild_core_scaled 无直接合成单元测试
- test_b3.py 75 例无 `rebuild_core_scaled` 直测（grep 确认）。短腿全重建路径仅经 base 恒等闸门（step4 内联构造，与 rebuild 逐行相同）+ 生产同口径 + 玩具 gross 间接验证。建议（可选）补一条 `rebuild_core_scaled(d, base_targets, …)==base_scaled` 的 s=1 重建恒等闸门。低风险（代码与生产逐行一致）。

### P2-5　「升对冲」经济表征方向数据依赖
- doc §5/task 称短腿缩放「β自适应净多=升对冲」。**探针 D**：正则高β空腿动量设置下，降空腿使账本 β 由−1.43→−0.59（负值减小），hedge=−l·β 由+1.43l→+0.59l（多头期货对冲**下降**）。代码机制（hedge_series 重估β）正确；对冲升降取决于 core β 符号，属实证/裁决项，宜在全量结果中如实披露方向，勿预设「升」。

---

## 三、生产零改动核实
`git status --porcelain`：无任何 tracked 修改（`M`）；研究目录 `results/fiveleg_improvement_20261201/` 整体未跟踪（`??`，新增工作未提交）。b3/test_b3 均 `git ls-files` 空（未跟踪）。**零生产文件改动声明属实**。只读 import 生产 helper（ecm/holdings_ledger/p01/p03/fiveleg_variant_utils/momentum_targetvol/portfolio_multifactor），未改其本体。

## 四、复跑退出码（本轮实测）
| 命令 | 结果 |
|---|---|
| `py -3.14 -B test_b3.py` | Ran 75 tests, OK（退出0） |
| `py -3.14 -B b3_crash_control.py --dry-run --outdir <temp>` | ALL PASS（退出0） |
| `py -3.14 -B <temp>/b3_mutation_probe.py` | 8/8 CAUGHT（退出0） |
| `py -3.14 -B <temp>/b3_review_probe.py` | A/A2/C/C2/C3/D/D2/E/E2/E3/F/F2 PASS；B/B2 证实 P2-1 fragility；B3 证不可达 |

## 五、结论
**通过，可跑全量。** 无 P0/P1。9 项审查重点全部 PASS，关键正确性（PIT/缩放恒等/资本化rf一次/base硬闸门/口径分离/崩溃窗）经独立证伪探针证实。5 项 P2 记录在案（P2-1 潜在fragility实际不可达、P2-2/3 doc计数与rebuild描述、P2-4 rebuild直测缺口、P2-5 升对冲方向数据依赖），均不阻断回测。全量须串行防OOM（两次CRSP面板），落盘后派独立验收。