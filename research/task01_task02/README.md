# ALPHA T12 · V10-REFINE03

S2-R 是预指定的条件研究候选。FINAL-R 是执行规则对照。技术结论见 [验收报告](TECHNICAL_REPORT_CN.md)，历史入口见 [修复路径](REPAIR_PATH_CN.md)。正式 V10、部署资格和 Task03 状态不变。

在本目录运行 Python 3.11.9。重放版本见 [requirements.txt](requirements.txt)，历史扩展依赖另见 historical-versions.txt。使用隔离环境。引擎及复核使用双精度，市价输入沿用原存精度，BLAS、MKL、OMP、NumExpr 为单线程。原 K9 为确定性 SVD。本次不拟合。禁止以 -O 跳过校验。输出放在仓库外的私有新目录。

## 无数据检出

~~~sh
python -B -X utf8 -m t12 smoke
python -B property_tests.py
python -B reference_tests.py
python -B -X utf8 -m t12 rebuild
~~~

前两条实际调用新旧执行路径和分段边界，第三条是十进制算术参照。第四条核对历史代码摘要和 Python 语法并列出依赖顺序，不执行训练。带参数的重建另见修复路径。

## Windows PowerShell

~~~powershell
$env:ALPHA_LOCAL = '../research-inputs/.local'
$env:ALPHA_DATA = '../licensed/catalog'
$env:ALPHA_DELIST = '../licensed/stkdelists.csv'
$env:ALPHA_OUT = '../research-output/t12-replay-01'
python -B -X utf8 -m t12 check
python -B -X utf8 -m t12 replay
python -B -X utf8 -m t12 verify
python -B -X utf8 crosscheck.py
python -B -X utf8 windows_check.py
~~~

## POSIX shell

~~~sh
export ALPHA_LOCAL="$HOME/research-inputs/.local"
export ALPHA_DATA="$HOME/licensed/catalog"
export ALPHA_DELIST="$HOME/licensed/stkdelists.csv"
export ALPHA_OUT="$HOME/research-output/t12-replay-01"
python -B -X utf8 -m t12 check && python -B -X utf8 -m t12 replay &&
python -B -X utf8 -m t12 verify && python -B -X utf8 crosscheck.py &&
python -B -X utf8 windows_check.py
~~~

Windows 已实测。POSIX 提供路径写法，未实测跨平台浮点一致性。示例盘符和目录由研究者配置。历史 C++ 层的 Windows 编译器及路径约定只涉及更早版本。

## 输入与输出

* [required.json](required.json) 逐项锁定 18 个重放输入。LOCAL 指向工作台的 .local，共用 private2 的 keys、prc、vol、mvel1、adjclose、cfacshr 及 DAILY-02 的 flags。DATA 下 Raw/crsp_daily_raw/_delist.parquet 提供事件，SOURCE 对应 ALPHA_DELIST。check 只校验重放输入。空缺、改版或未授权数据不能以公开样本补齐。
* verify 还读取原 FINAL/artifacts、D04-SHADOW-REFIT/S2_account、ACCOUNT_COMPARISON.csv、PAIRED_NW5.json 和 REFINE02 日账。crosscheck 另需 LEDGER02 的 L2 库存、各中间阶段事件、S0 至 S3 的 pred.parquet、TARGET_SUMMARY 及 CIZ 原始月分区。参见 [字段表](LINEAGE.csv)。对账需要完整旧证据链，重放本身不读取旧日账。
* 每条路径独立生成 full、static 和 prefix，分别对应完整账户、首篮子 1 亿美元试算和未来目标扰动的首 19 日。原始文件名保留 FINAL 政策标识，账户取父目录名。receipt.json 保存实际版本、时间和哈希。完成路径逐文件复核后复用。若某阶段无回执而目录已存在，保留失败目录并指定新的 ALPHA_OUT。verify 输出 tables 和 private，工作站上需保护两者。
* 先读 summaries/summary.csv、diff.csv、regressions.csv 和 attribution.csv。字段为 USD、股、名义或小数比例，年化截距和标准误为月值乘 12。成交覆盖按决策参考价，交易费按实际收盘价。未测的历史实验、受限数据、全量现金流水与可逆信号均不随公开仓库分发。


