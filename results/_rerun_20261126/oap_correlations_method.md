# OAP 与 AlphaLab 组合月收益相关

按收益实现月配对，使用供应方原始 LS 方向和各组合实际扣费收益。每一行单独删去任一侧缺失的月份，列出 Pearson 相关、重叠月数和实际起止月份。全期按各组合可用历史计算；2010–2020 和 2021 年以后为自然年月切片。120 个月覆盖标记只用于全期，短窗口保留观察。

小盘隔夜腿使用单腿开盘到开盘收益，末次退出可能在下月首个开盘。与 OAP 自然月收益按月匹配时存在这段隔夜差。实际逆波动旗舰使用统一账本已发布收益，跨月隔夜损益记入实际实现月份。五腿全期窗口长短各异，旗舰窗口从滚动权重热身结束后开始。

- PredictorLSretWide.parquet，SHA-256 `fc01df25d4383153cb3ae9e0dd730cc34b6d15a5207abeff09f34beda45bca58`
- combo_legs.csv，SHA-256 `25993e368ce8cd6bf4d792a7f28352a381f62a86e2bb05f9b874f7f7914540ee`
- riskparity_baseline_series.csv，SHA-256 `2894b9a4bd0abdb176dafdb7966d9dc0289f7df4e330bc662db631289e85e8f8`
