# AlphaLab 五腿 FF6 暴露补跑模块独立代码审查

## 一、总裁决

**裁决：暂不放行全量运行。P0=1，P1=5，P2=2。**

- 资本化口径、P04 单腿接账方式、FF6 日度到实现月复利、OLS/Newey-West 数学实现均未发现现行数值错误；独立复算与 statsmodels 一致到机器精度。
- 但全量入口存在一个已复现的 P0：组合实现月末尾为 `23:59:59.999999`，入口却用午夜时间戳计数，实际得到 `n=130`，必然触发 `n!=131` 异常，尚未进入 CRSP 重建即中止。
- 另有缺失数据静默处理、报告动态字段/单位、复现哈希、重复重活和测试覆盖等 P1。按预注册“P0/P1 未清不得跑重活”的规则，**当前不可跑全量**；应先修 P0、关闭 P1 并补测，再串行运行。旧 FF4/FF5 仍不重跑。

本次仅只读审查；未运行 CRSP、未调用完整 `reconstruct_books`、未重跑旧 FF4/FF5。唯一写入文件为本报告。

## 二、P0 / P1 / P2 清单

| ID | 级别 | 文件:行号 | 问题 | 影响 | 修法 |
|---|---|---|---|---|---|
| P0-1 | P0 | `results/sharpe_offensive_20261202/ff6_fiveleg_exposure.py:221-227` | `port_stats["n"]` 用 `index <= pd.Timestamp("2025-12-31")`，该时间戳是午夜；组合末月是 `2025-12-31 23:59:59.999999`，被排除。 | 全量入口必然得到 `n=130` 并抛出 `portfolio ledger reproduction failed`；安全探针已复现，`reconstruct_books` 未被调用。 | 用 `PeriodIndex` 的闭区间或字符串月份切片统一窗口；让 Sharpe 与 n 使用同一子帧，并断言末月时间戳等于实现月末。新增不加载 CRSP 的入口守卫测试。 |
| P1-1 | P1 | `ff6_fiveleg_exposure.py:39-53,69-73` | `ff6_monthly` 只拒重复日期、缺列和 inf，不拒 NaN；`groupby.prod()` 默认跳过 NaN，整月全 NaN 会变成 0。回归直接 `dropna()`，无重复、连续月或预期 n 守卫。 | 当前磁盘数据完整，故不是已发生 P0；但未来缺月会静默改变因子、缩小样本并污染显著性。探针证实整月全 NaN 被接受为 0，30 行回归静默变 29 行。 | 拒绝因子 NaN；月聚合使用 `min_count=1` 或显式计数；拼接后检查索引唯一、实现月连续、无静默丢行；生产入口断言每个序列 n=131。 |
| P1-2 | P1 | `ff6_fiveleg_exposure.py:152-210`，重点 `:167,174-195` | 报告样本数硬编码 131；未使用 `port_stats["n"]` 或回归 n。NW5 表只显示 R²，未显示 adjR²、条件数；alpha 系数显示年化%，但 alpha SE 显示未标单位的月频小数。 | n 变化会出具失真报告；预注册§9要求的 adjR²/条件数未在中文报告完整体现；年化系数与月频 SE 并排易误读。 | n 从实际回归/组合统计动态取得并校验各序列一致；补 adjR²、条件数；alpha SE 明确标“月频”，或把系数和 SE 同时年化。 |
| P1-3 | P1 | `ff6_fiveleg_exposure.py:260-267` | config 只记录 FF6 数据哈希和本文件代码哈希；未记录 P03 组合账本、rf 数据、P03/P04 配置、依赖代码、IPCA targets、CRSP 数据清单和包版本。 | 无法证明输出复现自同一组合/资本口径；依赖或配置变化不会被 manifest 发现，不满足预注册§3的代码/数据/参数哈希闸门。 | 增加完整 manifest：所有输入路径+SHA256、资本配置 asdict+哈希、p03/p04/p01/ecm 等代码哈希、Python/pandas/numpy/statsmodels/scipy 版本、CRSP/IPCA 数据版本或既有 manifest 标识。 |
| P1-4 | P1 | `ff6_fiveleg_exposure.py:124-147` | 先 `ecm.build_legs(books=True)` 完整加载 CRSP、特征和 core 分量，再第二次 `prepare`、第二次加载 `adjopen`、重算三个 core 信号。 | 数值路径正确，但全量重活约重复两次，增加运行时间和内存峰值/OOM风险；与项目“重活串行、及时释放内存”要求不符。 | 让 `build_leg_variants` 在同一次数据/特征遍历中返回 core 分量 targets/books，或共享 `d/op/zm/zi/zh52` 上下文；保留 `del+gc`，单进程串行。 |
| P1-5 | P1 | `results/sharpe_offensive_20261202/test_ff6.py:72-94` | 报告测试只检查子串；n=60 的合成报告仍写 131 也通过。组合复现测试用 `.loc[WIN_START:WIN_END]`，与生产入口的显式午夜 mask 不同，因此漏掉 P0-1。 | 7/7 通过给出虚假安全感；P0 入口缺陷、报告动态性和缺失守卫均无测试覆盖。 | 增加入口守卫测试（在 CRSP 前设 sentinel）、NaN/缺月/重复索引反例、报告 n/adjR²/条件数/SE单位断言、P04资本包装一致性和 core target/next-close 轻量测试。 |
| P2-1 | P2 | `ff6_fiveleg_exposure.py:214-217,256-268` | 输出存在性守卫有效，但 `--force` 后逐个直接覆盖最终文件，无临时目录、原子替换或写后校验。 | 写入中断可能留下新旧混合的 CSV/报告/config。 | 先写临时目录并校验 schema/n/哈希，再原子替换；失败时保留上一版完整产物。 |
| P2-2 | P2 | `ff6_fiveleg_exposure.py:33,169-171` | 中文报告未写 FF6 源路径/版本，也未披露指定文件的 SMB 与项目 canonical FF 数据并非同一序列。 | 指定源本身符合任务，但跨旧 FF4/FF5 比较时易误认为完全同源；config 有路径，报告读者通常看不到。 | 在方法/边界中注明 `DAta.updated/Compustat/raw/ff_fivefactors.parquet` 及哈希，并说明 SMB 与 `Data/ff_factors_daily.parquet` 的 vintage 差异。 |

## 三、口径、对齐与回归专项

### 3.1 资本序列与 P04 同口径

**结论：通过。**

- `book_capital_series` 直接调用 `p04.capital_ledger_frame`，与 P04 逐腿风格回归的调用完全一致：独立 `$1` 权益、默认 PB 配置、默认 10bp、同一 `rf_monthly`。对应 `p04_attribution.py:168-179` 与 `:1061-1066`。
- P03 的 `realized_month = formation_period + 1`，rf 按实现月匹配，`excess_total = total_net - rf`；不是对纯多空 P&L 机械减 rf。对应 `p03_capital_ledger.py:329-351`。
- 合成账本独立探针：包装函数与直接 P04 调用 `maxabs=0`，对账摘要完全相等。
- 首月手算：`total_net=0.03028916666666667`，`excess_total=0.02828916666666666`；若错误使用纯 P&L−rf 只得 `0.027`，证明资本化路径没有混用纯 P&L。
- core 三分信号与生产调用一致：`raw_momentum`、`build_intra_mom`、带先验符号的 `high52w`，均经 `zscore_frame`；`_targets(..., "equal")` 产生等权十分位多空目标，`_target_sleeve(..., d.close, "next_close")` 采用下一收盘成交。对应 `exp_combo_methods.py:146-149,201-204`、`factors.py:116-126`、`portfolio_multifactor_strategy.py:77-99`、`characteristics_alpha3.py:226-231`。
- 无新增未来函数：信号只用形成日及以前数据；next-close 账本在 t+1 收盘成交、t+2 开始赚新仓收益；P03 再按实现月+1匹配 rf。RESTATED、估计借券/融资/基差仍是既有边界，不是本模块新缺陷。

### 3.2 月份对齐与数据完整性

**结论：现行数据对齐通过；入口计数存在 P0-1，缺失守卫存在 P1-1。**

- 组合账本：131 行，`2015-02-28 23:59:59.999999` 至 `2025-12-31 23:59:59.999999`，索引唯一、单调、无 NaN；窗口无缺月、无重复月。
- `total_net - rf - excess_total` 最大绝对残差 `1.0061396160665481e-16`。
- 独立标准夏普：`1.3662483821428353`，与验收值 `1.3662483821428273` 差约 `8e-15`。
- FF6 指定文件：15,731 行，`1963-07-01` 至 `2025-12-31`；六因子无重复日期、无 NaN、无 inf；2015-02～2025-12 无缺月。
- 日度复利独立逐月循环与生产向量化结果最大差 `0.0`；生产月末索引为 `23:59:59.999999`，与组合 CSV 的微秒精度一致，拼接后完整样本 n=131。
- 指定 FF6 文件与项目 canonical 数据比较：mktrf/hml/umd 完全一致；SMB 最大绝对差 `0.0202`、平均绝对差 `0.00113179393385`。这是源/vintage 差异，不是对齐错误，但应按 P2-2 披露。

### 3.3 OLS / Newey-West / 显著性

**结论：数学实现通过。**

- OLS 含截距；HAC 使用 Bartlett 核、`use_correction=False`，lags 3/4/5 均输出。
- 手工逐观测构造三明治协方差，与 statsmodels 的最大差异：NW3 `6.72e-18`、NW4 `5.42e-18`、NW5 `3.79e-18`；与模块 manual 实现差异同量级。
- 确定性合成数据中，以正交残差构造已知 alpha/β：alpha 最大恢复误差 `2.17e-19`，六β最大误差 `3.89e-16`。
- p 值为双侧正态近似，星号阈值 `*** p<0.01`、`** p<0.05`、`* p<0.10`，实现正确。
- 对现有组合账本的独立轻量复算（非全量产物）如下；SE 为月频 alpha SE：

| 滞后 | n | alpha年化 | alpha SE | t | p | 显著性 |
|---|---:|---:|---:|---:|---:|---|
| NW3 | 131 | 3.6392% | 0.00061045 | 4.96798 | 6.7655e-7 | *** |
| NW4 | 131 | 3.6392% | 0.00060124 | 5.04410 | 4.5566e-7 | *** |
| NW5 | 131 | 3.6392% | 0.00059143 | 5.12772 | 2.9327e-7 | *** |

NW5：R²=`0.4288088566`，adjR²=`0.4011705754`，条件数=`66.3093917937`；β依次为 mktrf `-0.00652017`、SMB `-0.07948907`、HML `0.10652181`、RMW `0.17001972`、CMA `-0.07168320`、UMD `-0.02589428`。

## 四、测试评价

执行命令：

```bash
py -3.14 -B -m unittest test_ff6 -v
```

结果：**7/7 通过，0.108s，OK**。环境：Python 3.14.4、pandas 3.0.3、numpy 2.4.6、statsmodels 0.15.0、scipy 1.17.1。

优点：覆盖月复利、缺列、重复日期、manual NW 与 statsmodels 一致性、已知系数、报告字段存在性和组合夏普锚点。

不足：组合测试没有复刻生产入口的显式时间戳 mask，故漏掉 P0-1；报告测试只检查子串，未检查 n 动态、adjR²、条件数和 SE 单位；无 NaN/缺月/重复索引反例；无 P04 资本包装、core 目标/next-close、输出守卫和 config manifest 测试。因而“7/7”不能作为全量放行依据。

## 五、是否可跑全量

**当前不可跑。** P0-1 已通过安全探针复现：入口在 CRSP 前抛出 `{'n': 130, 'sharpe': 1.3662483821428353}`，`reconstruct_books` 未被调用。

建议顺序：

1. 修复 P0-1，并新增与生产入口一致的月份计数测试。
2. 关闭 P1：缺失/缺月守卫、报告动态字段与单位、完整 manifest、避免重复重活、补齐测试。
3. 重跑 `test_ff6` 及新增轻量反例，全部通过后再单进程串行全量。
4. 全量后验收：9 个序列均为 131 个连续实现月、无重复/缺失；NW3/4/5 完整；报告数字与 CSV 一致；输入/代码/配置哈希闭合；旧 FF4/FF5 不重跑。

## 六、只读边界与哈希

审查前后以下文件 SHA256 完全一致；工作树中其他既有未提交改动不是本次审查产生。唯一新增为本报告。

| 文件 | SHA256 |
|---|---|
| `results/sharpe_offensive_20261202/ff6_fiveleg_exposure.py` | `ae928c3f72857f3f6cb07ec13b264807a7508d82204e220f072ddc9be9cbfaa2` |
| `results/sharpe_offensive_20261202/test_ff6.py` | `7fb55383d159b96494484168eef09b2a2d567a27885932ab82748c9ee8565d57` |
| `results/sharpe_offensive_20261202/PRE_REGISTRATION.md` | `f1f31a4ece5300a68b26c6d32896b32e5cb0ce01b55385917d1c2ef9b3ee5f8e` |
| `results/fiveleg_improvement_20261201/p04_attribution.py` | `b955f4f145b5336e07e05937d0afff2e9037e60b88e5d4be10806b1cfb21bae5` |
| `results/fiveleg_improvement_20261201/p03_capital_ledger.py` | `c98865df04bf43ebb3c832d8811aa236c674f34d4224c929be4a016369df8adb` |
| `results/fiveleg_improvement_20261201/p01_baseline.py` | `7d86eb9679a3ead2f95efd099df2192dded09a7152fcd65c21779fcedbaa13f9` |
| `exp_combo_methods.py` | `575926918662a0d2c20ef36ff3fb678eef3f4381970eddd199f4e1a8fcbe504e` |

关键输入哈希：FF6 `37cb4747b03d8eb0fa7138565463f5fd4b9cf5c870aa03aab5c13105d67e41a7`；rf `88f99bb0be283670e584445d715485ff9a9006132b0b90e9c9ac5da60b7024a7`；P03组合账本 `b3c0b705f5a0c8a912616baf6775147246d5cfb48a2ed09e9c2aa9df11da17fd`；PB配置 `09675ed42909d9b23cc1a2eeb8ab1fa354c8b38ad72677bc68c54e8ef003859a`。
