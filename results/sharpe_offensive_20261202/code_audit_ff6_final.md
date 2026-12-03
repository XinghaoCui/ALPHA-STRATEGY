# AlphaLab FF6 最终放行确认

## 摘要

裁决：**可跑单进程串行全量**。P0=0、P1=0，仅剩2项P2。`required_inputs`共38项且全部存在；五入口实际生产本地依赖均已覆盖，真实导入28个项目模块无遗漏。`characteristics_pead`仅为未触发的惰性导入，不计生产依赖。指定测试16/16通过。残留P2为发布前异常可能遗留`.ff6_tmp`，以及发布前未读回校验schema/n/哈希；均不阻断。本次未跑CRSP、未改代码。

## 一、manifest 静态闭合证据

- `required_inputs()`：`ff6_fiveleg_exposure.py:39-63`，共 **38** 个必需路径，当前全部存在；本轮新增的8个代码文件均在列表中。
- 软件清单：`ff6_fiveleg_exposure.py:328-330` 已包含 `pyarrow`。
- 对指定五入口做 AST 本地导入闭包并递归追踪：语法闭包25个模块，其中24个在生产链且全部被manifest覆盖；唯一额外项是 `characteristics_alpha.py:93` 的惰性导入 `characteristics_pead.py`，仅由未调用的 `quarterly_chars_alpha()` 触发。
- 将FF6入口、P01/P03/P04及五入口联合闭包：共29个模块 = **28个manifest代码路径 + FF6入口自身`code_sha256`**；除上述非生产惰性导入外无遗漏。
- 真实导入探针（只导入 `exp_combo_methods`，不加载CRSP）：`sys.modules` 中28个项目内Python模块，**缺失0**；`characteristics_pead`未加载。
- 已覆盖的关键传递链包括：`exp_combo_methods → characteristics_alpha/alpha3/alpha4 → alpha_ops/factor_fundamentals_ext`；`sota_additions → characteristics_alpha2/flagship_optimize/capped_weights`；`portfolio_multifactor_strategy → characteristics_alpha2`；`factor_fundamentals_ext → factor_fundamentals`；`exp_weight_opt → exp_rebalance_freq`。

**结论：上一轮P1-R3-1已闭合。** 若未来启用 `all_chars_alpha()/quarterly_chars_alpha()`，需再把 `characteristics_pead.py` 加入manifest。

## 二、指定测试

执行目录：`C:\Users\21696\Desktop\ALphalab Trading Strategy\results\sharpe_offensive_20261202`

```bash
py -3.14 -B -m unittest test_ff6 -v
```

结果：**16/16通过，0.282s，OK**。测试未加载CRSP；仅有pandas 4的`concat(sort=...)`弃用警告，不影响结果。

## 三、上轮P0/P1闭合核验

| 上轮ID | 状态 | 当前证据 |
|---|---|---|
| P0-1 Period末月 | 闭合 | Period闭区间、连续月与`expected_n=131`守卫保留；缺月/重复月/expected_n测试通过。 |
| P0-2 生产命名不一致 | 闭合 | 生产序列统一为`leg_*`（`:278`），报告按同名读取（`:230-234`）；`test_run_full_production_naming`通过。 |
| P1-A `NaT`静默丢行 | 闭合 | `:98-99`显式拒绝；`test_nat_date_rejected`通过。 |
| P1-B / P1-R3-1 manifest不完整 | 闭合 | 38项必需路径、联合闭包28/28覆盖、真实导入缺失0，详见上节。 |
| P1-C 入口/发布测试不足 | 闭合 | `run_full`生产键、必需输入存在性、发布回滚测试均存在且通过。 |
| P1-2 报告动态字段/单位 | 闭合 | 动态n、月频alpha SE、adjR²、条件数、六β及NW3/4/5保留；报告字段测试通过。 |
| P1-4 重复重活 | 闭合 | `reconstruct_books()`仅调用一次`build_legs(books=True)`（`:186-194`）。 |

Review 2的P1-1/P1-3/P1-5已分别由P1-A/P1-B/P1-C闭合。**当前无残留P0/P1。**

## 四、残留P2

1. **P2-R3-1：发布前异常可能遗留`.ff6_tmp`。** `:310-320`创建临时目录后，若必需输入检查失败，会在进入`publish_files()`前抛错，外层尚无`finally`清理。当前输入完整，不触发；不影响正式产物正确性。
2. **P2-R3-2：发布前未独立读回校验schema/n/哈希。** `:314-335`写临时文件后直接发布，尚未在替换前核对6×131月序列、18行回归、报告序列名及内容哈希。回滚测试通过，但磁盘静默损坏或未来渲染回归仍可能在替换后暴露。

两项均为卫生/防御性P2，按预注册§3不阻断P0/P1已清的全量运行；正式`--force`发布前建议修复。

## 五、只读边界与关键哈希

本次未运行CRSP、未调用真实`reconstruct_books`、未修改生产代码或测试；项目内唯一写入为本报告。

| 文件 | SHA256 |
|---|---|
| `results/sharpe_offensive_20261202/ff6_fiveleg_exposure.py` | `cb353a27c4067d9596dda25a81293eee6f62cde980d7fb386518ca6f3fd6950e` |
| `results/sharpe_offensive_20261202/test_ff6.py` | `01c5f4ecb5cead8f4f4b6e875bb17e4a881e9afc6827042b8fa68099e2238f62` |
| `results/sharpe_offensive_20261202/PRE_REGISTRATION.md` | `45ab4cc4a07609ace3631af0f057627bfa62022132787836b54475621ade0b46` |
