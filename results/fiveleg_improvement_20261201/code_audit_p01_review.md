# P0-1 独立代码审查报告（code_audit_p01_review.md）

审查者：独立子智能体（未参与编写）　日期：2026-12-01　HEAD：7563246（已核 `git rev-parse`）
方法：逐行核读 + 独立合成探针（自建玩具，不复用 p01.toy_hand_net）+ 运行 test_p01.py / --dry-run（输出落 temp，未触碰仓库产物）+ 锚点独立复算。**未运行全量 build_legs。**
只读约束遵守：`git status --porcelain` 仅 `?? results/fiveleg_improvement_20261201/`，`git diff --check` 干净，生产文件零改动。本报告为唯一新增文件。

## 总裁决：**不通过，禁止启动全量**（1 项 P1，须先修）

| 项 | 判定 | 摘要 |
|---|---|---|
| 1 收益语义 | PASS | combined_net=纯多空P&L，excess 单次扣 rf，无重复 |
| 2 实现月映射(+1/复利) | PASS | label+1 正确、日复利正确、131 月预期正确 |
| **2b 主窗掩码边界** | **P1（阻止）** | **realized_month 纳秒末 vs WIN_END 午夜 → 末月 2025-12 被剔，实得 130≠131，静默 WARN，软锚点掩盖，测试不覆盖** |
| 3 标准夏普 | PASS | √12·mean(e)/std(e,ddof=1)，旧口径标 DEPRECATED |
| 4 对账恒等式 | PASS | naive≠combined 声称独立证实；硬校验<1e-10；gap 如实报告 |
| 5 MDD/CVaR/恢复期 | PASS | 含起始净值1；定义披露；玩具手算吻合 |
| 6 PIT/未来扰动 | PASS | p01 自身无未来函数；植入变异必抓 |
| 7 复现锚点 | PASS | 11-30/11-26 数字独立复算吻合 |
| 8 测试质量 | PASS（含 P2 缺口） | 16/16 通过；无活性空真断言；但掩码路径未测 |

P0：无。P1：1（2b）。P2：若干（记录后可跑，不单独阻止）。

---

## 1. 收益语义 — PASS

- `combined_net` 输出 = 纯多空 P&L：`net = gross − internal − charge`，`gross = realized_carry + Σ w·(m.gross − m.overnight_carry)`，全程**不含现金 rf**（holdings_ledger.py:214-249）。
- 全量腿序列同源：`legs[name] = _natural_book_series(holdings[name])["net"]` = 单腿 `combined_net`（exp_combo_methods.py:83-89, 259），亦纯多空。`scaled_core` 加期货对冲仍属 P&L，无 rf（holdings_ledger.py:177-203）。
- p01 `excess = port_net − rf` **单次**扣减（p01_baseline.py:109）。输入既非"已超额"序列，无重复扣 rf。
- 独立探针证实：`excess == port.values − rf_hand`（atol 1e-12）；dryrun/baseline_monthly.csv 第2行 0.012 − 0.0040076 = 0.0079924 ✓。
- 过渡口径（未占用现金 rf/保证金/融资/借券属 P0-3）在 config.semantics 与审查包§3 如实声明，未冒充总资本账本。符合预注册§1。

## 2. 实现月映射 — PASS（+1 对齐与复利本身正确）

- `real = lab + 1`（p01_baseline.py:97-98），缺 rf 直接 ValueError（100-102），禁静默丢月。
- 自然月约定独立核验：target_book 月标签 M 的持有段赚 `ret.iloc[i+2]`（i 从 idx(F_M) 到 idx(F_{M+1})−1），主段=日历 M+1 月第二交易日至末日；边界 carry（M+1 月末→M+2 月首段）经 `combined_net` 归入下一行标签 M+1（holdings_ledger.py:139-147, 227-248）。故**行标签 M ≡ 日历 M+1 月 P&L**，rf 取 M+1 正确。close/open 两时钟均成立（open 时钟 carry=末收盘→次开盘，holdings_ledger.py:124-140）。
- 末日完整性：最后形成月 2025-11，`has_next=False` → carry=0、主段终于 2025-12 末收盘（holdings_ledger.py:126-140），无未完整期被年化。
- rf 日复利 `(1+rf).groupby(period M).prod()−1`（p01_baseline.py:79-82）；独立探针：Feb 20 个营业日 0.0002 → 1.0002^20−1=0.0040076，Mar 22 日 0.0003 → 0.0066208，与 align_realized 输出逐位吻合 ✓。
- FF 数据核实：6561 行、date 列、1999-12-01..2025-12-31、rf 日度小数（mean 7.6e-5，非年化），与审查包§3 一致。
- 131 实现月（2015-02..2025-12）算术正确：(2025−2015)×12+(12−2)+1=131。

### 2b. 主窗掩码边界 — **P1（阻止全量）**

**缺陷**：`realized_month = real.to_timestamp(how="end")`（p01_baseline.py:105）产生**纳秒末**时间戳；run_full 掩码 `monthly["realized_month"] <= WIN_END`，`WIN_END="2025-12-31"`（p01_baseline.py:55, 574-575）被解析为**午夜** 2025-12-31 00:00:00。

**证据（独立探针，复现 run_full 掩码语义）**：
```
last realized_month = Timestamp('2025-12-31 23:59:59.999999')
WIN_END parsed      = Timestamp('2025-12-31 00:00:00')
n months passing mask = 130   (EXPECTED 131)
last month included? False
```
dryrun/baseline_monthly.csv 落盘值即 `2015-02-28 23:59:59.999999`，证实该纳秒末约定进入产物并参与比较。

**后果**：
- 主窗实得 **130 月（2015-02..2025-11）**，末个完整月 2025-12 被剔；与预注册§1/§6、审查包§6 固定的 131 月主窗不符。
- 仅打非阻断 WARN（p01_baseline.py:577-578），随后照常计算并落盘 stats，config.window.end 仍写 2025-12-31（与实际覆盖矛盾）。
- **软锚点掩盖**：独立复算 130 月 vs DOC_1130 → cagr diff −0.00044、sharpe diff −0.01909、mdd diff +0.00003，三项均 < 容差（0.002/0.02/0.002）→ `reproduction_pass=True`。即错误窗口下复现校验仍"通过"，sharpe 差 0.019 逼近 0.02 容差，锚点无法可靠拦截。
- **测试盲区**：16 例与 dry-run 均不调用 run_full 掩码（dry-run 用 3 月无掩码），故现有套件抓不到。

**判定依据**：属预注册§6"错误映射/主窗"类，确定性、静默、产物误标、且为后续 P0-2/3/4 比较的基准 → P1，阻止全量。非未来函数（无 PIT 穿越），故非 P0。

**最小修复建议（交编码者，审查者不改码）**：
1. 掩码改用 Period 比较：`rp = monthly["realized_month"].dt.to_period("M"); mask = (rp >= pd.Period("2015-02","M")) & (rp <= pd.Period("2025-12","M"))`；或掩码用 `real.to_timestamp(how="start")`；或 WIN_END 取纳秒末。
2. 将 `len(win) != EXPECTED_N` 由 WARN 升级为**硬错误**（预注册固定 131，数据完整时少月即缺陷）。
3. 新增单元测试：构造末月为 12 月的序列跑掩码，断言 n==131 且末月在内。

## 3. 标准夏普 — PASS

- `sharpe_excess = √12·mean(e)/std(e, ddof=1)`，e=port−rf，guard len>2 且 sd>0（p01_baseline.py:121-126）。
- 旧口径独立函数 `sharpe_mean_std_deprecated`（129-133），stats 行显式标 `sharpe_mean_std_DEPRECATED`+"禁止冒充标准夏普"（182-183）。
- 测试：手算 ddof=1 吻合（test_formula_hand_ddof1）、ddof=0 变异必抓（test_ddof_not_zero）、且断言新≠旧。dry-run 0.879295==手算 ✓。
- 注：guard `len(e)>2` 使 n=2 返回 NaN（探针 n=2 时 sharpe≠手算属预期 guard，非缺陷）；主窗 131 月不受影响。

## 4. 对账恒等式（审查包§5）— PASS（声称独立证实）

**编码者声称"Σw·腿net==combined_net 不成立"——独立验证成立**：
- 机制源码：carry 归一分母用**组合** net `realized_carry = carry/(1+net)`（holdings_ledger.py:248），单腿则用**单腿** net；previous 库存归一 likewise（247）；跨腿同 (clock,k) 订单 `groupby(level=[0,1]).sum()` 净额化（233-234）。
- **自建反例探针**（disjoint 股票 x/y、同 close 时钟 → **无净额化**，隔离 carry 分母效应）：
  - t1 gap ≈ −1.7e-18（无前期 carry，应为 0）✓
  - t2 gap = **8.46e-7 ≠ 0**，纯由 carry/(1+net_comb) vs carry/(1+net_leg) + previous 归一分母差 → 证实声称(b) ✓
  - t3（B 权重 0）gap = −4.48e-3（组合清算 y 付边界费 vs 单腿自然月）✓
- 净额化机制定量：test_cross_leg_order_netting 同股反向 → 组合费 0、naive 差 +0.001 ✓（holdings_ledger.py:238-241 orders!=0 过滤）。
- **独立第二实现** `_combined_recon`（字典 (clock,k) 订单簿，p01_baseline.py:235-274）vs `combined_net(details=True)`：p01 玩具与自建玩具上 max_combined_net/cost/turnover_diff 均 0.0，leg_diff 0.0，bridge_diff 1.7e-18 ✓。
- book_series 桥接 `natural−bs = rc_prev − carry + cost·(vol_bs−vol_nat)`（p01_baseline.py:206-222）代数与数值均吻合（bs 旧约定 carry 含当月、无 rc，holdings_ledger.py:164-174）。
- `netting_carry_gap` 逐月落 reconciliation.csv + max 作**信息项**不设阈值（p01_baseline.py:338-361），如实报告，未当恒等式断言 ✓。

**P2（记录，不阻止）**：
- `_combined_recon` 的 `recon_turnover = vol/2`（p01_baseline.py:269）**漏 internal_to**；生产 turnover=`vol/2+internal_to`（holdings_ledger.py:249）。探针置 internal_turnover=0.7 → det turnover 1.2 vs recon 0.5 → reconcile RuntimeError。方向为**保守误失败**（非误通过）。当前五腿月/季频再平衡每月环内仅 1 个 calendar 日 → internal_to=0（target_book:111-115），故全量 dto=0 不触发。建议补 internal_to 以忠实重构。
- d4 腿列校验：`legs` 提供但缺列时静默跳过（p01_baseline.py:312-317）；`(nat−ref).abs().max()` skipna 可掩 NaN 错配。当前调用传全 5 列、腿列在自身 book 日期非 NaN → 不触发。建议显式 NaN 处理。

## 5. MDD / CVaR / 恢复期 — PASS

- MDD 含起始净值 1：`c.cummax().clip(lower=1.0)`（p01_baseline.py:136-139）；test_mdd_includes_initial_nav [−20%,0,+1%]→−20% ✓。锚点路径首月为正 → mdd_clip==mdd_raw==−0.038674，约定不影响复现 ✓。
- CVaR：`thr=quantile(r,q)`（线性插值），`tail=r[r<=thr].mean()`（142-147），披露"历史尾部均值"；test_cvar_tail 5% 分位 −0.084 → 尾仅 −0.10 ✓。n=131 时 CVaR95≈最差 7 月均值，离散化已披露，可接受。
- 最长恢复期：nav 前置 1、`peak=max.accumulate`、连续水下计数、右删失 `under[-1]`（150-162）；恢复/删失两分支均测 ✓。
- 均基于 port_net（纯多空），口径披露一致；锚点 MDD 亦基于 port_net，可比。

## 6. PIT / 未来扰动 — PASS（p01 自身代码）

- align_realized 逐行映射、rf_monthly 按月 groupby → 改未来 rf/收益不变过去（test 13/14 通过，assert_frame_equal 逐行）✓。
- 继承生产无穿越：rolling_alloc `hist=legs.iloc[:k]` 严格 <t（exp_combo_methods.py:315，行 k−1 在行 k 决策收盘已完整含前 carry，注释确认）；combined_net 前向顺序。p01 未引入未来函数。
- 变异必抓：植入 carry+0.01 → reconcile RuntimeError（test 16）✓；标签月 rf 错配被精确值断言抓（test 6，各月 rf 不同）✓；ddof=0 被抓（test 5）✓。
- **P2（硬化）**：两个未来扰动测试用 `pd.testing.assert_frame_equal/assert_series_equal`，其对 NaN==NaN 判等 → 若上游全 NaN 则**空真通过**。当前上游有限（被他测试约束），非活性空真，但建议加 `assert base.notna().all().all()` / `len>0`。
- 覆盖边界（非缺陷，记录）：同日成交/未来标签泄漏位于生产 target_book（p01 只读继承，不在其新增逻辑内），p01 变异测试覆盖自身 recon/rf 路径，scope 合理；预注册§6"同日成交"闸门由生产侧既往审查承担。

## 7. 复现锚点 — PASS（数字独立证实）

- 独立复算 exp_signal_cap_fixed_paths.csv["0.6"]（131 月，2015-01-30..2025-11-28）：cagr 0.051408 / sharpe(mean,std) 1.686589 / mdd −0.038674，与 DOC_1130（0.0514/1.687/−0.0387）及 11-30 文档第14行吻合 ✓。
- DOC_1126（0.0508/1.707/−0.0406）与 riskparity_baseline_stats.csv iv 行（0.050799/1.707103/−0.040580）吻合 ✓。
- 同一收益路径（iv 滚动配比、形成标签 2015-01..2025-11），p01 经 build_legs+rolling_alloc("iv",60,6,36)+combined_net 复现，软校验（±0.002/±0.02/±0.002，WARN 非阻断）设计合理。
- **P2**：sharpe 容差 ±0.02 过松，无法拦截少 1 月（diff 0.019，见 2b）。建议收紧或对 n==131 硬断言，避免与掩码缺陷叠加产生误导性 reproduction_pass=True。

## 8. 测试质量 — PASS（16/16，退出码 0；含 P2 缺口）

- 实跑 `py -3.14 -B test_p01.py` → Ran 16 tests OK，EXIT=0 ✓。`--dry-run`（temp outdir）→ ALL PASS，EXIT=0 ✓。
- 覆盖关键路径：手算组合 net/carry 边界/净额化/夏普公式+ddof 变异/实现月对齐+缺 rf 报错/日复利/MDD 两例/恢复期两分支/CVaR/未来扰动×2/对账硬校验/植入变异。计数与审查包§8 一致（3+2+3+4+2+2=16）。
- 无**活性**空真断言：有限数据下 assertAlmostEqual/assert_allclose/assertLess 对 NaN 均失败；assertNotAlmostEqual 前置有限手算断言守护。
- **P2 缺口**：(a) 无测试覆盖 run_full 主窗掩码 → 2b 的 P1 对套件不可见（须补）；(b) 扰动测试 NaN 空真硬化（见§6）；(c) `_write_outputs` 存在性检查非原子（p01_baseline.py:460-468）：CSV 缺而 config 在时先写 CSV 再抛 → 部分落盘（边缘）；(d) rf_monthly 空月 prod=1→rf=0 静默（79-82），数据完整不触发，建议断言每实现月≥1 rf 日。

---

## 闸门结论

**不通过，禁止启动全量 build_legs。** 唯一阻断项为 **P1（2b 主窗掩码边界）**：数据完整（2025-12-31）时 run_full 仍因纳秒末 vs 午夜比较剔除末实现月，主窗 130≠预注册 131，静默 WARN + 软锚点 reproduction_pass=True 掩盖，且 16 例/dry-run 不覆盖该路径。须按§2b 修复（Period 比较 + n==131 硬断言 + 补掩码单元测试）后复审。

其余 7 项 PASS；P2（recon turnover 漏 internal_to、d4 静默跳过/skipna、扰动测试 NaN 硬化、锚点容差偏松、落盘非原子、rf 空月）记录在案，不单独阻止，建议随 P1 一并处理。无 P0（p01 未引入未来函数/标签穿越/错误成交时点/收益现金重复计算）。对账"naive≠combined"声称经独立反例证实成立，硬校验忠实（<1e-10），gap 如实报告。

**产物位置**：本报告 `C:\Users\21696\Desktop\ALphalab Trading Strategy\results\fiveleg_improvement_20261201\code_audit_p01_review.md`。探针输出落 `C:\Users\21696\AppData\Local\Temp\alphalab_audit_verify\dry`（未覆盖仓库 dryrun/）。

---

## 复审（P1 修复复核，独立子智能体，2026-12-01，HEAD 7563246 未动）

**裁决：P1 已正确修复；无新 P0/P1；可启动全量 build_legs。**

1. **代码核验**：p01_baseline.py:574-580 掩码改 Period 比较（`real_period = monthly["realized_month"].dt.to_period("M")`，与 `pd.Period(WIN_START[:7], "M")` / `pd.Period(WIN_END[:7], "M")` 比较）；切片正确（"2015-02-01"[:7]="2015-02"，"2025-12-31"[:7]="2025-12"）。`len(win)!=131` 升级为 `raise ValueError`（579-580），先于 stats/落盘 → 窗口错误无部分产物，硬错误符合预注册固定 131 月。
2. **独立探针**（自建 131 个纳秒末 realized_month 2015-02..2025-12，逐字复刻生产掩码表达式，用 p01 实际常量）：新掩码 n=131 且末月 2025-12 在内（last period="2025-12"）；旧字符串掩码 n=130 剔末月（WIN_END 解析为午夜）→ bug 属实、修复有效。边界：窗外 2015-01/2026-01 均剔；how="start" 午夜变体 n=131（Period 截断对时刻不敏感）；NaT→False→硬错误路径。
3. **实跑**：`py -3.14 -B test_p01.py` → Ran 17 tests OK，EXIT=0（含新 test_window_mask_includes_last_december，test_p01.py:212-223）；`py -3.14 -B p01_baseline.py --dry-run --force --outdir <temp>/dry_recheck` → ALL PASS，EXIT=0（未触碰仓库 dryrun/）。
4. **新问题排查：无**。lab_mask（587-588）虽仍用 Timestamp 比较，但 port.index=legs.index=book 键=交易月末**午夜**（exp_combo_methods.py:87 `pd.DatetimeIndex(book)`；锚点路径 2015-01-30..2025-11-28 佐证），2025-11-28<=2025-11-30 成立，无同类边界缺陷（纳秒末约定仅进入 realized_month 列，已被 Period 比较覆盖）。561 行 `len(port)!=131` 仍软 WARN，但 579 硬闸门覆盖主窗，可接受。
5. **P2 仍存在（记录，不阻断）**：recon_turnover=vol/2 漏 internal_to（269）；d4 缺列静默跳过（312-317）；扰动测试 assert_frame_equal/assert_series_equal 无 notna 守护（test_p01.py:158-175，非活性空真）；_write_outputs 非原子（460-471）；锚点 sharpe 容差 ±0.02 仍松（598-600，已被 n==131 硬断言缓解）。新增小注：掩码单元测试复刻表达式而非调用生产路径（run_full 依赖 CRSP 不可轻跑），建议将掩码抽为函数以防生产/测试漂移。
6. **只读遵守**：`git status --porcelain` 仅 `?? results/fiveleg_improvement_20261201/`（与前轮一致），生产文件零改动；本轮仅追加本节，探针/dry-run 输出落 `C:\Users\21696\AppData\Local\Temp\alphalab_audit_verify\dry_recheck`。