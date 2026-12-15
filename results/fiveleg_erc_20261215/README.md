# 五腿配权研究｜使用说明

[问题与冻结方案](PREREG.md) · [结论](REPORT.md) · [代码审查与复核](REVIEW.md)

正式对照是[修正后 V0、V10](../core_choice_20261215/out/current_summary.csv)。这里的风险平价只改变五条腿的资本比例。每月形成股票目标和核心的对冲、缩放按原配置计算。五腿内部权重加总为 100%；换成 V10 时再乘以 90%，另有 10% 市场。

## 复核已有结果

从仓库根目录执行。需要原有汇总、已冻结的输入和本地日因子表。先复算再作图。审计记录覆盖 out 下八张 CSV。图和目录根部三张解释表在审计通过后从月度数据另行生成。

```powershell
py -3.14 -B -X utf8 -u results/fiveleg_erc_20261215/audit.py
py -3.14 -B -X utf8 -u results/fiveleg_erc_20261215/diagnostics_erc.py
```

## 重建

只在有相同数据版本且该目录下尚无 out 的独立副本中执行。核对源文件摘要需要保留字节与换行。代码如有修改先独立审查。只允许一个进程加载 CRSP。重建后执行上面的独立复核与绘图命令。

```powershell
py -3.14 -B -X utf8 -u results/fiveleg_erc_20261215/experiment.py --test
py -3.14 -B -X utf8 -u results/fiveleg_erc_20261215/experiment.py
```

## 查表

| 文件 | 用法 |
|---|---|
| [单位腿损益](out/legs.csv) | 由上次已审计的 190 行月表抽取现役五列；形成日对应次月实现。初始两行分析师为尚未建仓。 |
| [预算](out/decisions.csv) | 22 次决策 × 6 组 × 5 腿。start、end 为估计窗实现月，decision 是决策月。model_rc 用各方法自己的矩阵，逆波动对应对角矩阵；sample36_rc 统一用 36 月样本协方差。 |
| [月度账本](out/monthly.csv) | 组合总收益 v0、v10，市场 mkt，现金 rf。换手、费用和名义为 V0 口径；lev=1 表示核心内部已缩放，外层未再加杠杆。 |
| [原生对账](out/checks.csv) | 按路径核对多空损益、V0、借券费、多空和期货名义、融资费、换手与交易费。 |
| [统计](out/summary.csv) | fixed、stress 对应 10、20 基点。收益和费用以小数记录，费用和换手按月平均。vol 是总收益年化波动，夏普的分母用超额波动。 |
| [配对](out/pairs.csv)和[删年](out/leave_year.csv) | ds、dc 分别为超额夏普差、复合年化差，方向为 spec 减 ref。筛选 holm 非空行得到预登记的六个比较。 |
| [归因](out/attribution.csv) | 常规费用，按月净超额回归；市场、六因子分别使用 Newey–West 5 阶截距区间。 |
| [风险](risk.csv) | 按月平均权重、重估日平均事前风险和全期实现代理。后者是各腿当月预算乘独立单位腿净损益，与五项合计的协方差除以合计方差。 |
| [费用](costs.csv)和[市场](market.csv) | 费用表为 V10 相对基准的年化算术差额，正数表示有利。市场同 β 参照用事后 β；最长落后为相对财富未收复旧峰的连续月数；打平现金的单边总费率按 10bp 成交量固定外推。 |
