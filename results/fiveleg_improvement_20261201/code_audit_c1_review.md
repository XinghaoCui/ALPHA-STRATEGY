# C1 资本效率腿子集 + 实测借券 mix —— 独立代码审查报告

- 审查对象：`c1_capital_efficient.py`（731 行）、`test_c1.py`（24 测试）、`PRE_REGISTRATION.md §12`
- 依赖只读核实：`p03_capital_ledger.py`（exposure_from_books 273-312 / build_ledger 318-375 / ledger_month 164-267 / CapitalConfig 114-158）、`b4_quality_core.py`（leg_natural_frame 349 / series_metrics 368 / capital_metrics 387 / window_mask 357 / _guard_outputs 609）、`exp_combo_methods.py` rolling_alloc 303-332、`holdings_ledger.py` Month 8-16 + combined_net、`data_loader.py` load_crsp 79-102
- 审查方式：只读。未修改 c1 代码、测试或任何生产文件。辅助反例脚本置于临时目录 `C:\Users\21696\AppData\Local\Temp\alphalab_audit_verify\c1_mutation_probe.py`（不属项目产物）。
- 审查日期：2026-12-02

## 总裁决

**有条件通过（conditional pass）。P0 = 0，P1 = 1，P2 = 8。**

核心算法（净空头口径、≤t 信息集、收益口径分离、配对圆块自助、硬闸门 NaN 守卫）实现正确，24 测试全过、dry-run 全 PASS、100 轮随机模糊对账最大残差 4.4e-16。但 **P1-1：实测市值档三分位的截面宇宙偏离预注册**——预注册 §12 明文"top3000 宇宙 mcap 三分位"，实现却对**全 CRSP 日度截面**（实测 2025-12-31 有 3657 名、2015-06-30 有 3771 名、2005-06-30 有 4793 名，均 >3000）取分位。这会系统性低估 mix_small、削弱"实测借券费高于统一"的效应，并可能定性扭曲"small 腿空头集中小盘"的逐腿诊断。**修复 P1-1 之前不建议跑全量**；其余 P2 不阻断，但建议一并处理。

## 一、必做验证执行记录

| 验证 | 命令/方式 | 结果 |
|---|---|---|
| 单元测试 | `py -3.14 -B -m unittest test_c1 -v` | **24/24 OK**（0.203s） |
| dry-run | `py -3.14 -B c1_capital_efficient.py --dry-run --force` | 全 PASS：手算 mix small=0.6667(=2/3)/mid=0.3333(=1/3)/S=0.75；净空头对账 <1e-10；实测借券费 0.001225 ≥ 统一 0.000808；子集重配 n=3/3；自助可复现 ΔSharpe=0.3763 CI[0.0734,0.5739] sig=True |
| 独立反例 | 临时脚本 M1-M5 + 100 轮 fuzz（见 §四） | 毛空头/反转档/偷看未来/NaN 空真均被闸门或手算抓住；非配对变异被 test_significant_pair 抓住 |
| 生产文件未改 | `git status --porcelain` + `git diff HEAD -- exp_combo_methods.py holdings_ledger.py data_loader.py` | 根目录生产文件无修改（diff 为空）；`results/fiveleg_improvement_20261201/` 整目录为未跟踪新目录，c1 仅只读 import p03/b4/p01/ecm/holdings_ledger，run_full 只写 `c1_*` 产物 |

注：dry-run 因 `dryrun_c1/` 已有产物、守卫拒绝覆盖，按任务要求加 `--force` 重跑；该目录仅为玩具产物（确定性重算，内容等价），非正式结果、非生产文件。

## 二、P0 专项结论（零容忍项，逐条）

### P0-1 未来函数 / 信息集 ≤t —— **通过**
- `measured_short_mix`（c1:153-208）逐月只用 `weights.loc[t]`、`books[name].get(t).target`、`mcap.loc[t]`（c1:167-179），无任何 shift(-1)/未来行访问。
- `net_short_by_name`（c1:116-136）只用形成日 t 的 target×w；small 腿 open clock 的 target 本身由 ≤t 收盘信息形成（生产 target_book 次开成交，holdings_ledger 已审计），mcap 取 t 日截面不超信息集。
- 权重来自生产 `ecm.rolling_alloc`（exp_combo_methods:303-332）：`hist = legs.iloc[:k]`，t 月权重严格只用 <t 行（含上月 deferred carry 已在 k-1 行完结，注释明确），past-only。
- 独立验证：秩改变型未来扰动（未来行列反转）下，正确实现 t0 mix 完全不变；偷看未来变异（shift(-1)）t0 mix 改变 0.667 → 可被抓住（见 §四 M4）。
- **结论：无未来函数、无标签穿越。** 但现有测试的扰动方式有弱点（P2-2）。

### P0-2 净空头口径与 exposure_from_books 一致 —— **通过**
- 逐行比对 c1:123-135 与 p03:287-308：同按 `(clock, k)` 累加 `target*w` 多空相消；clock 回退规则相同（`m.execution_clock or ("open" if name=="small" else "close")`）；同取 `v<0` 且 `k!=FUTURE_KEY`；缺 book 月同跳过（返回 None / ok=False）；NaN 权重行同整行跳过。毛空 vs 净空无混淆。
- 独立 fuzz：100 组随机 3 腿×10 股×12 月 books，`attach_measured_mix` 内 S 对账最大差 **4.44e-16**（闸门 1e-10）。
- 反例 M1：毛空头 0.6 对净空 0.2 → S 对账 RuntimeError 必抓（test_mutation_gross_short_caught 亦覆盖）。

### P0-3 收益口径分离（P1-1 旧 bug 不复发）—— **通过**
- `pure_run`（c1:277-280）→ `b4.series_metrics`（b4:368-384）只产 `sharpe_pure_pnl_DIAGNOSTIC`（√12·mean/std，不减 rf），无 `sharpe_rf_excess_STANDARD` 键；subset 行标 `caliber=pure_pnl_DIAGNOSTIC`（c1:605-608）。
- 正式 rf 超额仅 cap_PB/regT 行：`capital_run` → p03.build_ledger（rf 各现金池入账一次，p03:213-238）→ `excess_total = total_net − 实现月rf`（p03:351）→ b4.capital_metrics。无对纯 P&L 机械减 rf。
- 独立数值验证（M5）：玩具纯 P&L 诊断 Sharpe 与手算 √12·mean(net)/std(net,ddof=1) 逐位一致（差 <1e-12），排除"只换键名仍减 rf"的变异。
- 自助输入 `excess_measured_PB[v] = sub_c["excess_total"]`（c1:623）为资本化 rf 超额，口径正确。

### P0-4 现金 rf 重复入账 / 成交时点 / 维度 —— **通过**
- c1 不自算任何利息，全部委托 p03.ledger_month（已审计：rf 作用于互不重叠现金池、入账一次；违规缺口利差 P1-3 修复在位）。
- 成交时点沿用生产 books（close/next-close/next-open），c1 不改 Month 语义；mix 按形成日分类、借券费计于实现月，与 build_ledger 的 `real = idx.to_period("M")+1` rf 对齐一致。
- 维度：mix 三列与 cfg.borrow_tiers_bp 三档键匹配（p03:188-193 校验）；attach 按 date 索引对齐并强制全覆盖。

## 三、问题清单

### P1（1 项，阻断全量）

**P1-1 市值档三分位截面宇宙偏离预注册（top3000 → 全 CRSP）**
- 位置：c1:562-567（`load_crsp(columns=["permno","date","prc","shrout"])` 无 start/end/permnos 过滤，pivot 全量日度面板）；c1:139-150（`size_tiers` 对当日**全部**有限 mcap 取 1/3、2/3 分位）；c1:18-19、53、691（docstring/config 声称"top3000 宇宙截面，与生产同宇宙"）。
- 证据：预注册 §12 明文"top3000 宇宙 mcap 三分位"；生产 `build_leg_variants` 用 `prepare(top_univ=3000)`（exp_combo_methods:135），宇宙为滞后市值 top3000。实测 crsp_clean_daily 日截面名数 3657（2025-12-31）/3771（2015-06-30）/4793（2005-06-30），均超 3000，含大量 rank>3000 微盘。
- 影响：全宇宙 q33 低于 top3000 宇宙 q33（N≈3700 时全宇宙底 1/3 起点≈市值 rank 2467，而 top3000 底 1/3 起点=rank 2000）。rank 2000-2467 的空头（恰是 small 腿主力空头带，生产 small 袖珍腿 rank band 1001-3000）被误归 mid → **mix_small 系统性低估、实测借券费低估**，方向上偏袒 base5（对 drop-small 假设保守），但"实测"名不副实；逐腿诊断"small 腿空头集中小盘"（c1:350-374）可能定性失真；config tier_definition 陈述失实。
- 修法（任选其一，须与预注册一致）：(a) 复用生产 `prepare(top_univ=3000)` 的 mcap/univ 面板（只读）；(b) 对 load_crsp 结果按形成日（或滞后）市值 rank≤3000 逐日过滤后再取分位；(c) 若坚持全宇宙档，须先修订预注册 §12 并如实改 docstring/config 口径声明（不推荐，偏离经济动机）。同时建议加 start/end 过滤（见 P2-7）。
- 裁决：**修复前不得跑全量**（headline"实测 mix"语义与预注册不符）。

### P2（8 项，不阻断）

**P2-1 硬闸门参考值截断，容差余量仅 62%**
- c1:109 `P04_FULL_PB_SHARPE = 1.366248`，而 leave_one_out.csv NONE(full) 全精度为 **1.3662483821428273**；截断差 3.82e-7，GATE_TOL=1e-6，余量 6.18e-7。管线核实与 p04 完全同源（b4.leg_natural_frame ≡ p04:145 实现；同 rolling_alloc/LEG_START=2010-01-01/WIN=2015-02-01..2025-12-31/PB config/stats_block），确定性重算应逐位复现、闸门可过；但任何 >6.2e-7 的合法数值漂移（数据末端更新、BLAS 差异）都会误阻断。修法：引用全精度常数。另 c1:587-588 仅记录 base5_n_window 未断言 =131（EXPECTED_N），建议补断言（Sharpe 闸门本身可间接抓缺月）。

**P2-2 未来扰动测试用均匀缩放，抓不到偷看变异（测试弱点）**
- test_c1:75-81 对未来行 ×1000。三分位分类对**均匀缩放不变**（秩不变），故即使实现偷看未来行，该测试仍通过。独立探针证实：缩放扰动下偷看变异 mix 差=0（抓不到）；改用**秩改变**扰动（未来行列反转）差=0.667（必抓）。当前实现静态+探针均确认无偷看（P0-1 通过），但测试应改为秩改变扰动以真正具备变异检出力。

**P2-3 退化回退 mix=(1/3,1/3,1/3) 与 uniform 模式 cfg.short_mix=(0.4,0.3,0.3) 不一致**
- c1:184。docstring 称"回退统一 mix"，但 uniform 模式实际用 cfg 0.4/0.3/0.3。等权回退是合理建模选择且有 fallback_uniform 标记+计数上报（c1:267），不静默；建议要么改用 cfg.short_mix 保持"统一"语义一致，要么在 docstring/config 明示"等权回退"。空头 mcap 缺失归 small（c1:188-191）方向保守正确，予以肯定。

**P2-4 输出守卫漏 c1_config.json**
- c1:452-458 `_guard_outputs(outdir, list(tables), force)` 未含 config 文件名（对照 b4:618-620 含 b4_config.json）。边缘情形（CSV 不存在而 config 存在）下 config 可被无 --force 覆盖。修法：names 加 "c1_config.json"。

**P2-5 子集表 Δ 指标可能跨不同月样本，无索引一致性断言**
- c1:599 各子集 `leg_natural_frame(...).dropna()` 按**各自**腿的 NaN 剔月；若某腿存在缺月，no_small 等子集的有效月集可与 base5 不同 → c1:639-652 的 delta_sharpe/cagr/mdd 非同样本对比。自助 CI 用 common index（c1:316-318，正确），但表内点估 Δ 无此保护。修法：断言各子集 sub 索引与 base5 一致（或 n_months 相等），否则在共同窗上重算 Δ。全量跑后亦应核对 n_months 列。

**P2-6 leg_borrow_diag 口径混合 + 死参数**
- c1:350-374：`dates` 形参从未使用（调用传 None，c1:678）；mean_mix_* 对**全 book 历史**（含 2010 前，若 books 更早）取均值，而 borrow_fee_annual 用主窗 window_mask 子帧——同一行两种窗口。rf 覆盖 1999-12-01 起（实测 FF parquet），全历史 build_ledger 不会因缺 rf 阻断；单腿 PB（margin 0.15/0.15, policy=raise）经核算 L≈S≤1.5 时 need≪cap，无违规阻断风险。修法：删死参数；mix 均值也限定主窗或明示窗口列。

**P2-7 mcap 面板无 start/end/permnos 下推，内存峰值偏高**
- c1:563-565 加载 2000-2025 全量日度 28,080,645 行（parquet 1.68GB），pivot 约 6500 日×数万 permno 的 float64 宽表（~1.5-2GB），叠加常驻 books，峰值可达数 GB。生产 build_legs 已有类似全量 pivot 先例（exp_combo_methods:140-141），故非必然 OOM，但 c1 是**额外**一份面板。修法：start=LEG_START 前一年、end=WIN_END，并按 P1-1 修复下推 top3000 permno 集合（一并解决宇宙与内存）。串行运行要求已在 docstring 声明，认可。

**P2-8 反转档"变异测试"未真正运行变异实现（测试弱点）**
- test_c1:156-165 名为 mutation_reversed_tiers_caught，实际只断言正确 mix_small=2/3>0.5，并未执行反转规则。独立探针 M2 实跑反转实现：mix_small 由 2/3 变 0（a=100 归 large），手算断言必抓——闸门检出力真实存在，但测试应改为对反转实现断言失败，才具变异回归价值。

## 四、独立反例/模糊实验结果（临时脚本，不加载 CRSP）

| 编号 | 变异/检查 | 结果 |
|---|---|---|
| M1 | 毛空头（不净额）S=0.6 vs 净空 0.2 | attach S 对账 RuntimeError **caught** |
| M2 | 市值档反转（small=顶1/3）实跑 | mix_small 2/3→0，手算闸门 **caught** |
| M3 | 非配对自助（a/b 独立重采样） | 边际差异对上 paired CI[0.060,0.582] sig=True vs unpaired CI[-1.365,1.977] sig=False，宽度 6.4×；**test_significant_pair 可抓该变异**；a=a 零对 paired sig=False（正确） |
| M4 | 偷看未来 mcap（shift(-1)） | 秩改变扰动下 t0 mix 差 0.667 **caught**；正确实现不变；均匀缩放扰动抓不到（→P2-2） |
| M5 | 纯 P&L 诊断 Sharpe 数值手算 | 与 √12·mean/std 逐位一致（<1e-12），无机械减 rf |
| Fuzz | 100 组随机 3 腿 books，S 对账+sum=1 | 最大 S 差 **4.44e-16**，全部通过 |
| NaN | mix.short_notional=NaN 空真反例 | isfinite 守卫 RuntimeError **caught**（c1:224、228 写法正确，无 NaN 比较空真） |
| 闸门 | 参考值精度 | diff=3.82e-7 < tol=1e-6，余量 6.18e-7（→P2-1） |

## 五、测试评价

- 24 测试结构良好：手算封闭形式（mix 2/3、1/3、S=0.75）、净额口径反例、断点退化、attach 三类硬闸门反例、借券费方向、自助可复现/异种子/显著/零对/短样本、子集重配、口径键分离。全部通过且与独立探针一致。
- 两处变异检出力不足（P2-2 缩放扰动、P2-8 反转档未实跑变异），建议按 §四探针方式加固；另建议补：fallback 月标记计数断言、子集索引一致性断言（配合 P2-5）、gate 全精度参考。
- dry-run 五段手算/对账/方向/重配/复现全 PASS，与预注册 §12 玩具期望一致。

## 六、是否可跑全量裁决

**暂不可（有条件）。** 阻断项仅 P1-1（三分位宇宙偏离预注册 top3000）。修复方式明确（复用生产 univ/mcap 或逐日 rank≤3000 过滤），修复后：
1. 重跑 24 测试 + dry-run（应仍全过）；
2. 建议同时落 P2-1（全精度闸门参考）、P2-5（索引断言）、P2-7（start/end+permno 下推）；
3. 全量串行运行，先过 base5 统一 mix PB 硬闸门（预期逐位复现 1.3662483821428273），再核对各子集 n_months=131、fallback_uniform 计数、实测 mix_small 均值与逐腿诊断方向。

P0 四项专项全部通过：无未来函数、净空头口径与 p03 逐位一致、收益口径严格分离、rf 单次入账。c1 对生产文件零修改（git diff 为空，仅只读调用）。

## 附：关键证据行号速查

- 净空头：c1:116-136 ↔ p03:287-308；FUTURE_KEY 排除 c1:135 ↔ p03:303-304
- ≤t 信息：c1:167-179；rolling_alloc past-only：exp_combo_methods:303-332（hist=legs.iloc[:k]）
- 口径：c1:277-280 / b4:368-384（DIAGNOSTIC）；c1:254-274 / b4:387-394 / p03:351（STANDARD）
- 闸门：c1:211-233（S<1e-10、sum<1e-9、缺月 raise、isfinite 守卫）；c1:573-588（PB vs P04）
- 自助：c1:305-344（圆块配对、全样本点估、sig=(lo>0 or hi<0)、n<block+2→NaN）
- 宇宙偏差：c1:562-567 + 139-150 ↔ PRE_REGISTRATION.md:82-90（§12）↔ exp_combo_methods:135（top_univ=3000）
- P04 参考：leave_one_out.csv 行 NONE(full) sharpe_rf_excess_STANDARD=1.3662483821428273，n=131