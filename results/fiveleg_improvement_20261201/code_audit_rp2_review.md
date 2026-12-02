# RP-2 独立代码审查（未参与编写）— code_audit_rp2_review.md

- 审查对象：`results/fiveleg_improvement_20261201/rp2_max_screen.py` + `test_rp2.py` + `code_audit_rp2.md`
- 参照（只读核实）：`exp_combo_methods.py:126-268`、`characteristics_alpha3.py:143-267`、`holdings_ledger.py`、`fiveleg_variant_utils.py`、`b4_quality_core.py:151-318/811-990`、`p03_capital_ledger.py:96-338`、`p01_baseline.py:51-194/548-634`、`momentum_targetvol.py:110-120`、`portfolio_multifactor.py:103-110`、`sota_additions.py:77-82`、`factors.py:52-80`、`PRE_REGISTRATION.md`（§1/§4第三批/§6/§7/§8/§9/§11；RP-2 登记于 `trial_registry.csv:15`，协议无独立「RP-2节」，docstring 引§4第三批「核心过滤」家族属实）。
- 方法：逐行核 + 独立合成探针（不复用作者玩具断言）+ 实跑 `test_rp2.py`（51 tests OK）+ `--dry-run`（ALL PASS，输出改道临时目录避免覆盖 `dryrun_rp2/`）。环境 `py -3.14 -B`，pandas 3.0.3 / numpy 2.4.6。CRSP 日频起 2000-01-03（parquet 元数据），rf 起 1999-12-01，p01 `legs_range` 2000-01-31..2025-11-28。
- 探针脚本（临时工作目录，只读复核用）：`C:\Users\21696\AppData\Local\Temp\alphalab_audit_verify\probe_rp2_gate.py` / `probe_rp2_max5.py` / `probe_rp2_screen.py`。
- `git status`：仅 `?? results/fiveleg_improvement_20261201/`（新增），`git diff --stat` 空 → **零生产文件修改**属实。

## 裁决：**不通过（暂不可跑全量）** — 1 项确定性 P1 阻断；修复后通过

存在一个**确定性**使全量在 `[5/8]` 中止的闸门缺陷（P1）。其余为 P2（记录后可跑，建议全量前廉价加固）。选股/PIT/成交/风险/五腿/rf/CVaR 口径经独立探针核实**正确忠实**。裁决项属研究设计对照，按§6不阻断。

---

## P1（阻断全量，必须先修）

### P1-1 realized_vol 交叉校验闸门 `skipna=False` 且缺 NaN 位置断言 → 热身 NaN 确定性中止
- 证据：`rp2_max_screen.py:950-958`
  ```
  base_sigma = realized_vol_past(base_daily, base_gross.index, VOL_WIN_DAYS)   # :950
  prod_sigma = prod_realized_vol(base_daily, base_gross.index, VOL_WIN_DAYS)   # :952
  if not base_sigma.index.equals(prod_sigma.index): raise ...                  # :953-954
  diff_vol = float((base_sigma - prod_sigma).abs().max(skipna=False))          # :955
  if not np.isfinite(diff_vol) or diff_vol >= 1e-12: raise RuntimeError(...)   # :957-958
  ```
- 机理：`realized_vol_past`（rp2:305-315）与生产 `momentum_targetvol.realized_vol`（:110-120）为**逐字相同**实现，`min_obs=60`、`hist=daily.loc[:t]`。`base_daily=daily_returns_from_targets(base_targets,…,execution_lag=1)`（rp2:949）首行在**首个形成日+2**（`fiveleg_variant_utils.py:120-148`），故首个调仓月 `hist` 为空、前 ~3 月 `<60` → **两侧同位置 NaN**（热身）。`NaN−NaN=NaN`，`.abs().max(skipna=False)=NaN` → `not np.isfinite` → **RuntimeError，全量在 [5/8] 确定性中止**。`base_gross.index` 取 raw core book（rp2:947，自 ~2001 起），非 scaled book，热身 NaN 必然存在。
- 独立探针（`probe_rp2_gate.py`，真实结构合成）：
  ```
  first daily row 2000-02-02 | first rebal 2000-01-31
  sigma NaN months ['2000-01','2000-02','2000-03']; index equal True; NaN pos equal True; max finite diff 0.0
  rp2 gate diff_vol(skipna=False)=nan -> would RAISE: True
  b4  gate diff_vol(skipna=True)=0.0 -> would RAISE: False
  ```
- 对照 b4 加固版（`b4_quality_core.py:889-896`）：索引相等断言 + **NaN 位置一致断言**（:891-892）+ `max(skipna=True)`（:893）→ 热身 NaN 同位置被跳过，闸门通过。`code_audit_b4_review.md:41-42/105` 曾建议「索引相等 + skipna=False」，但其前提「NaN 在真实运行不可能发生」对 **sigma 序列不成立**（热身 NaN 必然）；b4 实际落地用的是 NaN 位置断言 + skipna=True（正确）。rp2 照搬了 `skipna=False` 却**丢掉了 NaN 位置断言** → 回归。
- 影响评级 **P1**：fail-closed（中止而非产出错误数字），但**确定性阻断全量**，按§6 P0/P1 阻止回测。非 P0（不产生未来函数/错误口径结果）。
- 修复（一行级，对齐 b4:889-896）：
  ```
  if not (base_sigma.isna() == prod_sigma.isna()).all():
      raise RuntimeError("realized_vol 交叉校验NaN位置不一致")
  diff_vol = float((base_sigma - prod_sigma).abs().max(skipna=True))
  ```
  或 NaN 位置断言后 `(base_sigma - prod_sigma).dropna().abs().max()`。建议同时给 core 恒等闸门（rp2:963-969，当前 `skipna=False` 但 core_nat 无 NaN 故安全）补 NaN 位置断言以名实相符。
- 注：单元测试/dry-run **不执行该闸门**（run_dry 无生产交叉校验），故 51 tests + dry-run 全过仍掩盖此缺陷；只有全量才触发。

---

## P2（记录后可跑；建议全量前廉价加固）

### P2-1 MAX1≥MAX5 恒等闸门容差 1e-12 对 float32 衍生 MAX5 过紧 → 近 tie 假违反可致 P0 中止
- 证据：`rp2_max_screen.py:936-941`（`viol = (both & (sigs["max"] < sigs["max5"] - 1e-12)).sum()`，违反即 raise）；`d.ret` 为 float32（`factors.py:55` `load_crsp(float32=True)`、:61 ret pivot）；生产 `_topk_mean`（`characteristics_alpha3.py:154-164`，:251 调用）在 **float32** 上 `np.sort/np.nanmean` 累加 → MAX5 带 float32 舍入噪声（~1e-8 绝对，收益 0.1-0.5 量级）。`sigs["max"]` 经 rolling 升 float64（pandas 3.0.3 实测），但 MAX5 帧（g3 初始化 float64、赋 float32 值）仍携 float32 舍入。
- 独立探针（`probe_rp2_max5.py`）：top5 全等于 max 的近 tie 情形，`MAX5 > MAX1 + 1e-12` 占 **12493/200000（6.2%）**，超出量 3.7e-9~3e-8；一般互异 top5 **0/50000** 违反。
- 评估：真实数据中「5 个完全相等 float32 日收益且为窗口 top5」概率低（多为 0 收益停滞日，max=0 时 mean=0 精确无违反），但跨 ~1.26M 格非零；该闸门为**硬 P0 中止**，假阳性即阻断。评级 P2（低概率、fail-closed）。
- 修复：dtype 感知容差（如绝对 1e-6 或相对 1e-6），或比较前统一 float64 并以 `np.finfo(float32).eps × max|ret|` 量级容差。与 P1-1 一并修最经济。

### P2-2 多头侧 tie-break 与生产相反（降序 rank-first vs 生产 qcut 内升序 rank-first）
- 证据：`rp2_max_screen.py:237-239`（`desc=score.rank(method="first",ascending=False)…; base_long=desc[:n_long]`）；生产 `fiveleg_variant_utils.py:39`（`qcut(score.rank(method="first"),10)` 升序）。注释 rp2:221/236 与审查包§5 称「tie-break 与生产一致」——**对多头侧在精确同分下不成立**。
- 独立探针（`probe_rp2_screen.py` A 段）：n=60 注入同分（s5..s9 相等，升序 rank 51-55），`base_long` 生产取 s9、rp2 取 s5（**多头名单分歧**）；空头侧一致；**连续 composite（真实情形）逐位一致 PASS**（n=51/55/63/60）。
- 评估：composite 为 z 分数连续浮点和，精确同分测度零 → 实际影响 ~0。但「多头恒等不动」保证在 tie 下不严格。评级 P2。
- 修复（更稳健且消除分歧）：`build_variant_targets`（rp2:270-298）已持有生产 base 目标 `bt`，直接由 `bt[bt>0]/bt[bt<0]` 取 base_long/base_short 名单，而非对 composite 重排 → 多头恒等与空头候选名单精确等于生产，tie 无关。

### P2-3 死代码（cosmetic）
- `rp2_max_screen.py:120` `weighted_decile_target` 导入未用；:114 `import p01_baseline as p01` 别名未用（实际用 :115-117 from-import）；:914 `h52raw = g3["high52w"].where(d.univ)` 赋值未用（b4 残留，g3 已 del 但 h52raw 仍占一帧内存）。建议清理。

### P2-4 零存活回退时 n_dropped 语义
- `rp2_max_screen.py:256-260`：回退 base 空头时 `n_dropped = n_short − len(surv) = n_short`（全剔），但实际回退恢复 base 名单（净剔 0）。与 `short_fallback` 标志并读可解释（test_rp2:199 固定该语义），建议 docstring 注明「n_dropped=筛剔数（回退前）」。轻微 reporting。

### P2-5 经济方向解释（非代码缺陷，裁决/解释项）
- docstring（rp2:11）假设「剔高 MAX → 改善空头 alpha / 降崩溃尾部」。按 BCW MAX 溢价，高 MAX 股**平均跑输**（天然有利空头），剔之大概率**降低平均空头 alpha**、换取反弹尾部保护；「改善 alpha」方向理论上存疑， plausible 收益是尾部/反弹防护。玩具反弹月方向 sanity 为合成构造（已正确标注非采纳证据）。按§6 审查者不得因预期效果阻止运行；此项供结果解释与裁决，不阻断。

---

## 逐项核实（任务 9 项，独立探针 + 实跑）

1. **MAX 定义 PIT — 正确**：`max_ret_signal=rolling(21,min_periods=15).max()` 止于形成日 t（含 t，仅≤t；rp2:166-176）。窗边界 t−20 含/t−21 剔、形成日尖峰计入、次日尖峰不计、追加未来极端日不变过去 MAX、min_obs<15→NaN（test_rp2:61-124 + dry-run + probe C）。生产 `max_ret` 为 **top5 均值（MAX5，BCW）**（alpha3:251），主定义 MAX1 单最大，差异**如实标注**（rp2:43-44/607-610，max5_q80 诊断变体复用生产帧）。MAX1≥MAX5 硬校验存在（rp2:937-941）但容差见 P2-1。
2. **筛逻辑 — 正确**：剔**高** MAX/IVOL（`bad |= (s>=thr)`，rp2:252），joint=**OR**（rp2:247-252）；剩余等权归一 **−$1**（rp2:264-265）；零存活回退 base 端 + flag（rp2:256-258）；缺失=保留（`.fillna(False)`，rp2:252）；多头恒等（连续，rp2:259；tie 见 P2-2）；每侧 $1（probe B 手算 12 股独立复核：方向/归一 −1.0/回退/缺失保留/多头不变/$1 全 PASS）。分位=当月全 eligible universe `rank(pct=True)`（rp2:198-211，与 B4:151-165 同约定）。
3. **base 恒等硬闸门 — 部分缺陷**：core 自然月 net 逐位 `<1e-10` + 索引相等（rp2:963-969，core_nat 无 NaN，skipna=False 此处安全）；realized_vol `<1e-12` + 索引相等（rp2:953-958）**缺 NaN 位置断言 + skipna=False → P1-1**。b4 加固版有 NaN 位置断言（b4:891-892/904-905），rp2 未继承。
4. **总风险可比 — 正确**：每侧名义恒 $1（rp2:264-265，probe B）；多头恒等；同生产 target-vol(12%,cap1.5,126d)（rp2:305-323 ≡ ecm:241-242）+ rolling36 past-only β 对冲（`hedge_series` portfolio_multifactor:103-110，`shift(1)` past-only）+ 共享 iv3 权重（`iv3_weights` sota_additions:77-82 `rolling.shift(1)` past-only，rp2:927 一次计算全变体共享）；波动比信息带 [0.80,1.25] 标记不否决（rp2:1043-1050）；mean σ̂/lev/β/n_short 逐变体上报；`freeze_base_W` 诊断隔离选股 vs 配比反馈（rp2:1076）。隔离选股而非风险，设计成立。
5. **成交时点 — 正确**：core `next_close`（rp2:995 `ecm._target_sleeve(...,"next_close")` → `holdings_ledger.target_book:54-149`，首收益形成日+2）；MAX 形成日收盘可知（≤t）。同日成交变异必抓（test_rp2:396-411 + dry-run §8）。
6. **五腿接入 — 正确**：筛后 core 替换 → `leg_natural_frame(...).loc[2010:].dropna()` → `ecm.rolling_alloc(l5,"iv",warmup=60,reest=6,vol_win=36)` → `combined_net` → p03 `exposure_from_books/build_ledger`（regT warn/PB raise，沿用 `p03_config_*.json`，ESTIMATE 标注 `p03._estimate_flags()`）。参数与 p01:51-56/548-560 **逐项一致**。rf 超额=实现月(label+1)（`p01.align_realized:85-110`，缺 rf 报错），标准夏普 √12·mean(e)/std(e,ddof=1)（`p01.sharpe_excess:121-126`，test 显式断言 ≠ mean/std）。base 五腿 vs p01 `baseline_stats.csv` 软校验（rp2:1138-1146）。rf 覆盖 1999-12+ ⊇ core 实现月（scaled 自 ~2003）→ align 不报错。
7. **崩溃/CVaR — 正确**：反弹窗（实现月）2009-03..12 / 2020-04..12（rp2:155-156），逐变体 core 最差月/CVaR95/均值/月数（rp2:365-380），全样本 CVaR95/99/MDD 同报；不覆盖窗→NaN 如实标注（test_rp2:454-468 + dry-run §7）。core scaled 自 ~2003 覆盖 2009。`cvar`=≤q 分位尾部均值（p01:142-147）。
8. **测试质量 — 非空真**：实跑 **51 tests OK**；手算 MAX/筛/归一独立复核（probe B 用**不同于作者玩具**的 12 股数据）；变异必抓独立证实（probe D：no-op→base 相等被 `assertFalse(base.equals)` 抓；方向翻转→h 留空被 `assertNotIn('h')` 抓；归一 −0.5 被 `assertAlmostEqual(-1.0)` 抓；center 窗未来泄露被 PIT 测试抓）。base=生产 decile 60/63（无 tie）逐位一致；非整除十分位名数取自生产目标（n=51 不对称 5/6 正确处理，probe A）。
9. **裁决项 — 全部如实登记**（`config.NEEDS_ADJUDICATION` rp2:605-629）：MAX1 vs MAX5 主定义；阈值粗网格 0.70/0.80/0.90 未扫参、joint=OR（AND 未实现）；drop-renormalize（集中度上升）vs B4 顺延补名；IVOL=21日 FF3（非 252/FF5）；缺失=保留/全 universe 分位/零存活回退/波动比信息带/p03 ESTIMATE 费率。与 B4 机制差异表（审查包§10）属实。

## 其他核实
- 输出保护：同名产物存在即拒覆盖需 `--force`（rp2:586-602，预注册§9）；dry-run 写 `dryrun_rp2/`，本次复核改道临时目录未覆盖正式产物。
- 内存：重导入全在 run_full 分支；逐变体 `del raw_v,daily_v; gc.collect()`；g3 取帧后 del（h52raw 残留见 P2-3）；11 变体串行（§9 防 OOM）。
- PB raise 策略：若组合保证金违反会中止（p03:336-337 继承行为，非 rp2 缺陷）；regT warn 截断。估算 L+S≈2-3、F≈0.3-0.5 下 PB 0.15(L+S)+0.1F<1 通常不违反。

## 复跑命令
```
py -3.14 -B results/fiveleg_improvement_20261201/test_rp2.py                 # 51 tests OK
py -3.14 -B results/fiveleg_improvement_20261201/rp2_max_screen.py --dry-run --outdir <tmp>   # ALL PASS
py -3.14 -B <tmp>/probe_rp2_gate.py     # P1-1 证实：rp2 闸门 RAISE / b4 闸门 PASS
py -3.14 -B <tmp>/probe_rp2_max5.py     # P2-1 证实：float32 近 tie MAX5>MAX1
py -3.14 -B <tmp>/probe_rp2_screen.py   # P2-2 tie 分歧 + 筛/PIT/变异独立 PASS
```

## 结论
代码忠实复刻生产口径，PIT/成交/风险缩放/五腿/p03/rf 超额/CVaR 经独立探针核实正确，测试非空真且变异必抓，零生产改动。**唯一确定性阻断为 P1-1（realized_vol 闸门 skipna=False 缺 NaN 位置断言 → 全量 [5/8] 中止）**。修复 P1-1（对齐 b4:889-896：NaN 位置断言 + skipna=True）后**通过审查、可跑全量**；建议同时廉价加固 P2-1（MAX5 容差）/P2-2（多头名单直接取自生产目标）。P2-3~P2-5 记录即可。裁决项属研究设计对照，按§6/§7 不阻断。全量须串行（§9），落盘后派独立子智能体验收（result_audit_rp2.md，§6）。