# AlphaLab FF6 暴露模块修复独立复审（Review 2）

## 一、总裁决

**裁决：暂不放行全量。P0=1，P1=3，P2=1。**

- 上轮 P0 的 Period 末月排除问题已真实修复：独立复算主窗 `n=131`，末月 `2025-12-31 23:59:59.999999` 被包含，标准夏普为 `1.3662483821428355`，与验收值差 `8.22e-15`；生产入口探针已通过组合/FF6 守卫并到达 CRSP 重建前的 sentinel。
- 指定单测 **12/12 通过**，但测试仍没有走生产 `run_full` 入口，且报告测试手工构造 `leg_*` 名称，掩盖了一个新的 P0。
- **新 P0：生产回归序列名为 `core/small/wq40Q/neissQ/ipca`，报告渲染却读取 `leg_core/leg_small/...`。** 不加载 CRSP 的合成五腿探针复现 `KeyError: 'leg_core'`，失败发生在 `[3/5]` 回归完成后、`[4/5]` 发布前。若直接跑全量，会在完成 CRSP 重活后崩溃。
- 另有 3 项 P1：FF6 的 `NaT` 日期会被 `groupby` 静默丢弃；manifest 仍缺 CRSP/Compustat 及传递依赖代码，且缺失路径被静默省略；测试未覆盖真实入口、生产命名和 manifest/发布路径。
- 原子写仅为单文件 `os.replace`，不是多文件集合原子发布；注入第二个文件替换失败后已复现新旧文件混合。
- 因此当前**不可跑全量**。旧 FF4/FF5 不应重跑。

本次未运行 CRSP、未调用真实 `reconstruct_books`、未修改生产代码。唯一项目内写入为本报告；探针脚本位于系统临时审查目录。

## 二、必做验证与独立探针

### 2.1 指定测试

命令：

```bash
py -3.14 -B -m unittest test_ff6 -v
```

结果：**12/12 通过，0.125s，OK**。环境：Python 3.14.4、pandas 3.0.3、numpy 2.4.6、statsmodels 0.15.0、scipy 1.17.1。

### 2.2 Period 闭区间与夏普

独立从 P03 组合账本按 `Period("2015-02") <= month <= Period("2025-12")` 复算：

| 项目 | 结果 |
|---|---:|
| n | 131 |
| 首实现月 | 2015-02-28 23:59:59.999999 |
| 末实现月 | 2025-12-31 23:59:59.999999 |
| 月末 Period | 2025-12 |
| 标准夏普 | 1.3662483821428355 |
| 与验收值差 | 8.22e-15 |
| 月唯一/连续 | 是/是 |

另以 sentinel 替换 `reconstruct_books` 调用真实 `run_full`：组合与 FF6 月频读取后正常到达重建步骤，未触发 CRSP。**上轮 P0-1 已闭合。**

### 2.3 FF6 月频与缺失/重复守卫

实际指定 FF6 文件：15,731 行，`1963-07-01` 至 `2025-12-31`；无 `NaT`、无重复日期、无 NaN/inf；月频 750 个月，主窗 131 个连续实现月。独立逐日循环复利与生产向量化结果最大差 `0.0`。

反例结果：

| 反例 | 结果 |
|---|---|
| 因子值 NaN | 拒绝：`FF6 contains inf or NaN` |
| 重复日日期 | 拒绝：`FF6 duplicate dates` |
| y 内部 NaN | 拒绝：缺月守卫 |
| y 末月 NaN | 拒绝：`n=59 != expected 60` |
| 缺月 | 拒绝：缺月守卫 |
| 重复实现月 | 拒绝：重复月守卫 |
| 同月两个不同时间戳 | 拒绝：连续月数量守卫 |
| **日期为 `NaT`** | **接受；该行被 groupby 静默丢弃，返回行数由 2 降为 1** |

生产回归仍使用 `dropna()`，但 `expected_n=131` 与主窗原始行数守卫会阻止普通 NaN/缺月静默缩样本；**剩余缺口是日期 `NaT` 在月聚合前被静默删除。**

### 2.4 Newey-West 手算

使用真实组合主窗与 FF6 月频，独立按 Bartlett 核逐观测构造三明治协方差，并与 statsmodels `cov_hac(..., use_correction=False)` 对照：

| 滞后 | n | alpha 年化 | alpha SE（月频） | t | p | 手算 vs statsmodels 最大协方差差 |
|---|---:|---:|---:|---:|---:|---:|
| NW3 | 131 | 3.639243% | 0.0006104503 | 4.96798 | 6.7655e-7 | 4.28e-18 |
| NW4 | 131 | 3.639243% | 0.0006012377 | 5.04410 | 4.5566e-7 | 3.79e-18 |
| NW5 | 131 | 3.639243% | 0.0005914331 | 5.12772 | 2.9327e-7 | 3.31e-18 |

NW5：R²=`0.4288088566`，adjR²=`0.4011705754`，条件数=`66.3093917937`；六β依次为 mktrf `-0.00652017`、SMB `-0.07948907`、HML `0.10652181`、RMW `0.17001972`、CMA `-0.07168320`、UMD `-0.02589428`。OLS/NW 数学实现通过。

### 2.5 报告动态 n

以 37 个月合成样本调用生产 `render_report`：报告含 `37个实现月`、`n=37`，不含 `131`；六β、NW3/4/5、adjR²、条件数、月频 SE 标记均存在。**报告动态 n 与单位修复通过。**

### 2.6 新 P0 的生产命名探针

探针仅替换 CRSP 重建为五组合成 131 月 book，book 键严格采用生产 `p04.LEGS`（`core/small/wq40Q/neissQ/ipca`），其余调用真实 `run_full`：

```text
[3/5] FF6 NW3/4/5 ...
[4/5] 原子落盘 ...
KeyError: 'leg_core'
```

对应静态链路：

- `ff6_fiveleg_exposure.py:134` 生成无前缀键；
- `:219-221` 以相同键写入 `series`；
- `:228-234` 回归行沿用该键；
- `:173-174` 报告却按 `leg_*` 取值。

### 2.7 多文件发布失败探针

在绕过上述报告命名问题后，预置四个旧产物，并在第二个 `os.replace` 注入失败：第一个 CSV 已替换为新版，其余三个仍为旧版，`.ff6_tmp` 及三个新文件残留。**当前不是集合原子发布。**

## 三、上轮问题闭合表

| 上轮 ID | 结论 | 证据/残留 |
|---|---|---|
| P0-1 Period 末月 | **闭合** | Period 闭区间；n=131；夏普复现；真实入口 sentinel 通过。 |
| P1-1 缺失/缺月/重复守卫 | **部分闭合，残留 P1** | NaN、缺月、重复月、expected_n 已守；`NaT` 日期仍被静默丢弃。 |
| P1-2 报告动态字段/单位 | **闭合** | 动态 n、alpha SE 月频、adjR²、条件数、六β、NW3/4/5 均验证；完整 SE/t/p 在 CSV。 |
| P1-3 完整 manifest | **部分闭合，残留 P1** | 已补 P03 账本、rf、P03/P04 配置、部分代码、IPCA targets、软件版本；仍缺 CRSP/Compustat 与传递依赖代码，缺失路径被静默省略。 |
| P1-4 重复重活 | **闭合** | 仅一次 `ecm.build_legs(books=True)`；已删除模块级第二次 `prepare/adjopen/core` 重建。 |
| P1-5 测试覆盖 | **部分闭合，残留 P1** | 12 项覆盖多数反例；但没有 `run_full` sentinel，报告测试手造 `leg_*`，无 manifest/发布集成测试，因而漏掉新 P0。 |
| P2-1 原子写 | **部分闭合，残留 P2** | 已用临时目录；但只逐文件替换，失败会留下新旧混合产物。 |
| P2-2 FF6 源/vintage 披露 | **闭合** | 中文报告已写指定源路径及 SMB vintage 差异。 |

## 四、残留 P0 / P1 / P2

### P0-2：生产序列键与报告读取键不一致

- 文件：`ff6_fiveleg_exposure.py:134,219-234,173-174`；`test_ff6.py:78-79`。
- 影响：全量 CRSP 重建和回归完成后必然在报告渲染处抛 `KeyError`，无正式产物；属于阻断性 P0。
- 修法：统一命名。建议在生产 `series`/回归行层统一为 `leg_*`（或报告改用 `p04.LEGS`），并增加使用真实生产键的 `run_full` 轻量集成测试。

### P1-A：`NaT` 日期静默丢行

- 文件：`ff6_fiveleg_exposure.py:39-55`。
- 影响：缺失日期行不进入月聚合，可能用剩余日因子替代完整月份而不报错；违反“无静默丢行”。
- 修法：在 `set_index/sort_index` 后显式拒绝 `d.index.isna().any()`，并补 `NaT` 反例测试。

### P1-B：manifest 仍不完整

- 文件：`ff6_fiveleg_exposure.py:260-277`。
- 缺失：CRSP 主数据、Compustat clean/link 数据，以及 `exp_combo_methods` 的 `data_loader/factors/factor_eval/characteristics_alpha*/portfolio_multifactor*/holdings_ledger` 等传递依赖代码；`if p.exists()` 还会静默省略缺失输入。
- 影响：无法证明五腿重建复现自同一数据/代码集合，不满足预注册§3的哈希闸门。
- 修法：列出所有实际输入与代码依赖；必需路径缺失应失败而非省略；CRSP 可记录完整 SHA256 或既有可信数据 manifest 标识。

### P1-C：测试未覆盖生产入口和发布链

- 文件：`test_ff6.py:72-96` 及全文件。
- 问题：组合测试只复刻 Period mask，没有调用 `run_full`；报告测试手造 `leg_*`，与生产键不同；无输出存在守卫、manifest 完整性、临时目录/替换失败测试。
- 影响：12/12 通过仍可伴随全量入口 P0。
- 修法：增加 sentinel 入口测试、生产键集成测试、manifest 必需项测试和发布失败测试。

### P2-A：多文件发布非集合原子

- 文件：`ff6_fiveleg_exposure.py:253-284`。
- 影响：替换中途失败会混合新旧 CSV/报告/config，并残留临时目录。
- 修法：发布前读回校验 schema/n/哈希；采用版本化目录加指针切换，或失败回滚已替换文件。

## 五、专项结论

1. **Period 窗口真实闭合，n=131 与夏普 1.366248 均复现。**
2. **普通 NaN/缺月/重复月守卫有效，生产 expected_n 会阻止静默缩样本；但 `NaT` 日期仍是静默丢行缺口。**
3. **统计与报告数值正确**：alpha、六β、SE、t/p/显著性、NW3/4/5 完整；动态 n、adjR²、条件数、alpha SE 月频单位正确。五腿明细的完整 β SE/t/p 在 CSV，中文报告为摘要表。
4. **五腿重建已避免第二次 CRSP 重活；P04 独立 $1 权益包装与 P04 直接调用一致，单测通过。**
5. **manifest、原子写和测试链尚未完全闭合。**

## 六、是否可跑全量

**当前不可跑。** 必须先修 P0-2，并关闭 P1-A/B/C；P2-A 建议在正式 `--force` 发布前修复。修复后应重跑 12 项及新增生产入口/命名/manifest/发布测试，再做一次不加载 CRSP 的 sentinel 验证。

全量验收范围应为**组合 + 五腿共 6 个序列**，每个序列 131 个连续实现月、无重复/缺失；NW3/4/5 完整；报告与 CSV 序列名和数字一致；manifest 能覆盖全部实际数据/代码/配置/软件版本。旧 FF4/FF5 不重跑。

## 七、只读边界与哈希

审查期间未运行 CRSP，未修改生产文件。临时探针位于：

- `C:\Users\21696\AppData\Local\Temp\alphalab_audit_verify\ff6_review2_probe.py`
- `C:\Users\21696\AppData\Local\Temp\alphalab_audit_verify\ff6_review2_publish_probe.py`

关键文件审查前后 SHA256 一致：

| 文件 | SHA256 |
|---|---|
| `results/sharpe_offensive_20261202/ff6_fiveleg_exposure.py` | `e246d010f03d3c44950359cc76d1eb7895a8364f6f400bfc0930e97778b01348` |
| `results/sharpe_offensive_20261202/test_ff6.py` | `21644d1a436dd2e4403b6fa68dd75e81344104c151da2a5c76b60796410e4ff6` |
| `results/sharpe_offensive_20261202/PRE_REGISTRATION.md` | `45ab4cc4a07609ace3631af0f057627bfa62022132787836b54475621ade0b46` |
| `results/fiveleg_improvement_20261201/p04_attribution.py` | `b955f4f145b5336e07e05937d0afff2e9037e60b88e5d4be10806b1cfb21bae5` |
| `results/fiveleg_improvement_20261201/p03_capital_ledger.py` | `c98865df04bf43ebb3c832d8811aa236c674f34d4224c929be4a016369df8adb` |
| `results/fiveleg_improvement_20261201/p01_baseline.py` | `7d86eb9679a3ead2f95efd099df2192dded09a7152fcd65c21779fcedbaa13f9` |
| `exp_combo_methods.py` | `575926918662a0d2c20ef36ff3fb678eef3f4381970eddd199f4e1a8fcbe504e` |

工作树中其他既有未提交改动不是本次审查产生。
