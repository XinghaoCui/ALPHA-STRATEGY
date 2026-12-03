# AlphaLab FF6 暴露模块第三轮修复独立复审（Review 3）

## 一、总裁决

**裁决：暂不放行全量运行。P0=0，P1=1，P2=2。**

- 上轮阻断性 P0（生产序列键与报告读取键不一致）已真实闭合。使用生产 `p04.LEGS` 键、仅替换 CRSP 重建与资本包装的独立 `run_full` 探针完整走通回归、报告和发布，六序列均为 `PORT_fiveleg` 或 `leg_*`，无 `KeyError`。
- `NaT`、缺月、重复月、NaN 和 `expected_n` 反例均被拒绝；指定单测 **16/16 通过**。发布注入第二个文件替换失败后，无论旧产物完整还是部分存在，都能精确恢复旧集合并清理临时目录。
- **仍有一项 P1：manifest 没有覆盖全部实际加载的传递依赖代码。** 静态导入闭包与真实导入进程均发现遗漏，其中 `characteristics_alpha.py` 是 `exp_combo_methods.py` 的顶层直接依赖，`characteristics_alpha2.py`、`alpha_ops.py`、`factor_fundamentals.py`、`capped_weights.py` 等也位于实际生产依赖链；它们不在 `required_inputs()` 中，因此 config 的代码哈希集合不完整。必需路径缺失会失败，但“必需路径集合”本身仍不完整。
- 该 P1 不构成当前数值计算错误，却直接违反预注册§3及上轮 P1-B 的代码/数据/参数哈希闸门；按“P0/P1 未清不得跑重活”，**当前不可跑全量**。不是“只剩 P2”的情形。

本次未运行 CRSP、未调用真实 `reconstruct_books`、未修改生产代码。项目内唯一写入为本报告；独立探针位于系统临时审查目录。

## 二、必做验证与独立探针

### 2.1 指定测试

命令：

```bash
py -3.14 -B -m unittest test_ff6 -v
```

结果：**16/16 通过，0.274s，OK**。环境：Python 3.14.4、pandas 3.0.3、numpy 2.4.6、statsmodels 0.15.0、scipy 1.17.1。测试未加载 CRSP。合成入口测试有 pandas 4 的 `concat(sort=...)` 弃用警告，不影响结果。

### 2.2 独立探针总表

探针脚本：`C:\Users\21696\AppData\Local\Temp\alphalab_audit_verify\ff6_review3_probe.py`。

| 探针 | 结果 |
|---|---|
| 生产键 `run_full` | 通过；返回 0，18 行回归，序列为 `PORT_fiveleg/leg_core/leg_small/leg_wq40Q/leg_neissQ/leg_ipca`；报告含 `leg_core`；30 个 manifest 条目均有 64 位哈希；成功后无 `.ff6_*` 残留 |
| FF6 日期含 `NaT` | 拒绝：`FF6 contains NaT dates` |
| 回归内部缺月 | 拒绝：`expected 60, got 59` |
| 回归重复实现月 | 拒绝：`FF6 regression index has duplicate months` |
| `expected_n=131`、实际 60 | 拒绝：`n=60 != expected 131` |
| y 内部 NaN | 拒绝：按缺月守卫报错，未静默变 59 行 |
| manifest 附加不存在的必需路径 | 拒绝：`FileNotFoundError: missing FF6 manifest inputs`；四个旧产物哈希全部不变 |
| 发布第 2 个 `os.replace` 失败、旧产物完整 | 拒绝；旧集合逐文件 SHA256 完全恢复，无临时目录残留 |
| 发布第 2 个 `os.replace` 失败、旧产物部分存在 | 拒绝；旧集合及“原本不存在”的状态完全恢复，无临时目录残留 |

生产键探针只 stub 了 `reconstruct_books` 和 `book_capital_series`；组合读取、FF6 月频、131 月窗口、回归、报告、完整 manifest 哈希和发布均走生产代码。它证明入口不再有命名 `KeyError`，不构成真实五腿数值验收。

### 2.3 月份守卫的边界

- `ff6_monthly()` 自身拒绝 `NaT`、重复日、缺列、NaN/inf，并保证月索引唯一且递增；它不单独声明整段日频历史必须逐月无缺口。
- 月频历史缺月会在 `regress_ff6()` 的连续月守卫被拒绝；主窗还受 `expected_n=131` 与生产 `smask.sum()==131` 双重约束。因此**生产回归链不会静默缩样本**。
- `dropna()` 仍位于重复/连续月检查之前，但后续唯一性、连续性和 `expected_n` 会拒绝被静默丢弃的内部月或端点月；独立 NaN/缺月反例通过。

## 三、上轮问题闭合表

| 上轮 ID | 结论 | 证据 |
|---|---|---|
| P0-1 Period 末月 | **闭合** | 组合主窗 n=131，标准夏普锚点通过；真实入口测试继续通过。 |
| P0-2 生产命名不一致 | **闭合** | `series[f"leg_{nm}"]` 与报告 `leg_*` 一致；独立生产键 `run_full` 完整通过。 |
| P1-A `NaT` 静默丢行 | **闭合** | `ff6_fiveleg_exposure.py:95-96` 显式拒绝；单测和独立探针均复现拒绝。 |
| P1-B manifest 不完整 | **部分闭合，残留 P1** | CRSP、Compustat、行业、配置和多数代码已补齐，缺失路径会失败；仍漏实际传递依赖代码，见 P1-R3-1。 |
| P1-C 测试未覆盖入口/发布链 | **闭合** | 新增生产键 `run_full`、`NaT`、expected_n、必需输入存在性和回滚测试；16/16 通过，独立探针另行验证缺项失败和部分旧集回滚。 |
| P2-A 多文件发布非集合原子 | **闭合** | 临时目录发布，异常时恢复旧文件或删除本轮新增文件；两种旧集状态探针均精确恢复。 |
| P1-2 报告动态字段/单位 | **闭合** | 动态 n、月频 alpha SE、adjR²、条件数、六β与 NW3/4/5 保留并通过测试。 |
| P1-4 重复重活 | **闭合** | `reconstruct_books()` 仅一次 `build_legs(books=True)`，未恢复第二次 CRSP 重建。 |
| P2-2 FF6 源/vintage 披露 | **闭合** | 中文报告保留指定源路径及 SMB vintage 差异说明。 |

## 四、残留 P0 / P1 / P2

### P0

**无。**

### P1-R3-1：manifest 漏记实际传递依赖代码

- 位置：`ff6_fiveleg_exposure.py:39-60`（`required_inputs`）、`:314-324`（manifest 生成）。
- 静态本地导入闭包识别到 29 个模块，`required_inputs()` 只覆盖其中 19 个；入口自身另由 `code_sha256` 记录。真实导入生产模块后，`sys.modules` 中仍有多个项目内已加载模块不在 manifest。
- 已确认的实际生产链例子：
  - `exp_combo_methods.py:43` 顶层导入 `characteristics_alpha._monthly_from_daily`，而 `characteristics_alpha.py` 未列入 manifest。
  - `sota_additions.py:49` 顶层导入 `characteristics_alpha2`；生产 `build_leg_variants()` 在 `exp_combo_methods.py:227` 调用 `sota_additions.iv3_weights()`。
  - `characteristics_alpha4.py:44` 导入 `alpha_ops`，而 `all_chars_alpha4()` 是生产 wq40Q 信号依赖。
  - `factor_fundamentals_ext.py:42` 导入 `factor_fundamentals`；`sota_additions.py:54,77-82` 经 `capped_weights` 计算生产 core 权重。
  - 此外 `flagship_optimize.py`、`labels_zh.py` 等也被上述模块顶层导入并实际加载。
- 影响：上述任一代码变化不会被 config 的哈希闸门发现，无法证明结果复现自同一代码集合；违反预注册§3及上轮明确修法。
- 修法：按生产调用链补齐本地代码（至少覆盖已确认依赖，并以自动化导入闭包防漏）；必需路径继续缺失即失败。补一项“删除/注入一个传递依赖路径时 manifest 失败”的轻量测试。无需重跑旧 FF4/FF5。

### P2-R3-1：发布前异常会遗留 `.ff6_tmp`

- 位置：`ff6_fiveleg_exposure.py:307-332`。
- manifest 缺项探针在 `publish_files()` 之前抛错，旧产物保持不变，但临时目录未清理。不会造成新旧正式产物混合，属于卫生/可诊断性问题。
- 建议用外层 `try/finally` 覆盖临时目录创建后的全部步骤。

### P2-R3-2：发布前未读回校验 schema/n/哈希

- 位置：`ff6_fiveleg_exposure.py:307-332`、`:63-88`。
- 临时文件写入后未独立读回校验行数、序列、schema 和内容哈希。当前生成路径正常，回滚探针通过；但磁盘静默损坏或未来渲染回归仍可能在替换后才暴露。
- 建议发布前读回四个产物并核对 6×131 月序列、18 行回归、报告序列名及哈希。

## 五、是否可跑全量

**当前不可跑全量。** P0 已清零，但 P1-R3-1 未闭合；预注册明确要求 P0/P1 未清不得跑重活。关闭该 P1 后，若新增轻量测试仍为 16/16（或新增后全过）且生产键 sentinel 探针通过，可进入单进程串行全量。

全量验收仍应为：组合 + 五腿共 6 序列、每序列 131 个连续实现月、无重复/缺失；NW3/4/5 完整；报告与 CSV 的 `leg_*` 名称和数字一致；manifest 覆盖全部实际数据、代码、配置和软件版本；旧 FF4/FF5 不重跑。

## 六、只读边界与哈希

审查前后以下 SHA256 完全一致；生产文件零修改。工作树其他既有未提交改动不是本次审查产生。

| 文件 | SHA256 |
|---|---|
| `results/sharpe_offensive_20261202/ff6_fiveleg_exposure.py` | `7fe112d05025baab7370e8073e41cc1863be257f2fefbde64592a547c4fd91f9` |
| `results/sharpe_offensive_20261202/test_ff6.py` | `01c5f4ecb5cead8f4f4b6e875bb17e4a881e9afc6827042b8fa68099e2238f62` |
| `results/sharpe_offensive_20261202/PRE_REGISTRATION.md` | `45ab4cc4a07609ace3631af0f057627bfa62022132787836b54475621ade0b46` |
| `results/fiveleg_improvement_20261201/p04_attribution.py` | `b955f4f145b5336e07e05937d0afff2e9037e60b88e5d4be10806b1cfb21bae5` |
| `results/fiveleg_improvement_20261201/p03_capital_ledger.py` | `c98865df04bf43ebb3c832d8811aa236c674f34d4224c929be4a016369df8adb` |
| `results/fiveleg_improvement_20261201/p01_baseline.py` | `7d86eb9679a3ead2f95efd099df2192dded09a7152fcd65c21779fcedbaa13f9` |
| `exp_combo_methods.py` | `575926918662a0d2c20ef36ff3fb678eef3f4381970eddd199f4e1a8fcbe504e` |
