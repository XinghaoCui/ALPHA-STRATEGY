# ALPHA-LEV-01 · 杠杆配置、风险预算与资本使用效率

[中文研究报告](Research_CN.pdf) · [English report](Research_EN.pdf) · [中文简报](Brief_CN.pdf)

**建议维持正式 R1。** 正式月账平均总名义 1.0055×，现金借款为零。1 亿美元原目标实施账的 1.5× 相比 1× 净 CAGR 提高 2.37 个百分点，成交率下降 4.67 个百分点。5,000 万美元 P5 1.25× 仅是条件案例，交付未通过。GA03 NOT_PASSED，未更改生产或交易状态。

[下载 GPT 审阅包](ALPHA-LEV-01_GPT_Review.zip?raw=true) · [图表预览](figures/preview.png) · [12 张图及数据索引](figures/index.csv)

研究覆盖 2015 年 2 月至 2025 年 11 月。全期均为开发样本，账户结果来自历史模拟。

| 研究问题 | 核对材料 |
| --- | --- |
| 收益、成交和风险如何随杠杆变化？ | [主表](results/metrics.csv) · [配对结果](results/paired.csv) · [通过条件](results/gates.csv) |
| 如何衡量借款、抵押和交割风险？ | [方法](METHODS.md) · [研究协议](protocol.md) · [审计记录](AUDIT_CN.md) |
| 如何复核结果？ | [审阅指南](REVIEW_GUIDE.md) · [复算说明](REPRODUCE.md) · [数据来源](SOURCES.md) · [校验清单](SHA256SUMS) |

在当前目录运行 python -I -B -X utf8 review.py 可离线核对汇总结果。建议使用 Python 3.12，安装 NumPy 和 pandas。逐券重放另需获得原始数据授权。公开材料不包含供应商原始面板、逐券持仓或运行日志，也不授予数据再分发或实盘交易权限。

## 公开版 R1-V1

本目录展开保存研究代码、报告源稿、图表、汇总结果和 267 条模拟账户路径。审阅包保留七条核心日账和月度证据。两种版本各自附有 SHA-256 清单。

本地冻结原包 ALPHA-LEV-01_FINAL.zip 的 SHA-256 为 f037bd6e61fcf75d7ab47025ec22852df08b1d8138415d1fb83cd3e46e94da91。公开版调整了阅读入口、许可说明和本机路径示例，省略运行日志、旧版故障源码和旧版中间表。报告 PDF、正式研究代码与结果沿用冻结版本。
