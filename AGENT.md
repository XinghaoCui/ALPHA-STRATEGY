# AGENT.md — ALPHA STRATEGY 项目指南

任何 agent 接手本项目前先读完本文件。它说明目标、数据、已完成的工作和必须遵守的规则。

## 1. 我们要做什么

用 CRSP 美股日频数据（2000–2025，约 2800 万行）构建一个系统化的量化交易策略。
仓库：https://github.com/XinghaoCui/ALPHA-STRATEGY （**私有**）。
策略方向尚未定（候选：动量 / 反转 / 量价 / 基本面因子），由项目负责人决定后再开工。
路线预期：因子构建 → 单因子检验（IC、分组回测）→ 多因子合成 → 含成本的组合回测。

## 2. 数据清单（全部只存本地，绝不入库）

| 路径 | 内容 |
|---|---|
| `Data/crsp_clean_daily.parquet` | 主数据：28,080,645 行 × 28 列，2000-01-03 .. 2025-12-31，1.68GB，37 个 row group，按 permno, date 排序 |
| `Data/ff_factors_daily.parquet` | Fama-French 日频因子：6,561 行，1999-12-01 .. 2025-12-31，列 = date, mktrf, smb, hml, umd, rf, mkt（小数收益） |
| `Data/preview.csv` | 主数据前 200 行（permno 10001 / EWST），已核对与 parquet 完全一致 |
| `Data/CRSP_Daily_Manual_v2.pdf` | CRSP 官方字段手册，字段含义拿不准时查它 |
| `TAQ Level1 Data/export.xlsx` | TAQ 一级报价样本（443KB），尚未使用 |
| `Data.zip` | Data 目录的压缩包（1.66GB） |

主数据 schema：`permno`(int64), `date`(timestamp[ns]), `ticker`/`primaryexch`/`prcflg`(string)，其余 22 列 float64：
prc, open, high, low, close, cfacpr, cfacshr, adjprc, adjopen, adjhigh, adjlow, adjclose, ret, delret, tot_ret, rf, exret, vol, turnover, shrout, mktcap, mvel1。

**CRSP 关键惯例（写策略必须知道）：**
- `permno` 是永久证券 ID；ticker 会被回收复用，跨时间关联一律用 permno。
- `prc` 为负 = 当日无成交、取买卖报价中点；价格类信号一律用 `adj*` 复权价。
- `ret` 为含分红的日小数收益；`delret` 为退市收益；`tot_ret` 是补全退市收益后的总收益（回测用它，避免退市偏差）；`exret = tot_ret - rf`。
- `mktcap` 单位是千美元；`mvel1` 是前一日市值、单位百万美元；`shrout` 单位千股。

## 3. 已经做了什么（2026-11-13）

1. 创建私有仓库 ALPHA-STRATEGY，本地 `git init`，remote origin 已关联，main 分支已推送。
2. 写好 `data_loader.py`（pyarrow 实现，列裁剪 + 过滤下推到 row group）：
   - `load_crsp(columns, start, end, permnos, tickers, float32, categorize)` → 一次性读入 DataFrame
   - `iter_crsp(batch_size, ...)` → 分批迭代，内存恒定
   - `load_ff(start, end)` → FF 因子；`crsp_info()` → 只看元数据不加载
3. 测试全部通过：preview 200 行 × 28 列逐列一致；AAPL 2020 过滤得 253 行；分批全量扫描合计 28,080,645 行；全量读 7 核心列 2.0 秒 / 0.95GB 内存。
4. `.gitignore` 已排除所有数据文件（Data/、Data.zip、TAQ 目录、*.parquet、*.zip、*.xlsx）及 output/。
5. 安装 vectorbt 1.2.1（Python 3.14 兼容）；`backtest_momentum.py` 示例回测跑通：12-1 动量、月调仓、top1000 池选 top100 等权、费 10bp+滑点 5bp。2000–2025 成本后：年化 5.71% / 夏普 0.49 / 最大回撤 -35.2%；市场基准 8.32% / 0.51 / -54.6%。全流程 94 秒，结果在 output/（仅本地）。
6. 因子调研三轮完成（12 个研究子代理）：常规四家族 22 方向；美国一手来源（复制/衰减证据、买方实践、流动性/低波、ML 前沿）；非常规因子约 30 方向（文本/情绪/期权/做空/内部人/事件/网络/另类数据）+ 数据获取清单（P0 免费 / P1 WRDS / P2 商业放弃）。关键外部资源：openassetpricing.com（212 因子公开收益，可对照）、jkpfactors.com（153 因子 93 国）。
7. 本文件（AGENT.md）创建。

## 4. 读数据的标准方式

```python
from data_loader import load_crsp, load_ff, iter_crsp

df = load_crsp()                          # 全量 28 列（约 7GB 内存，机器 32GB 可承受）
df = load_crsp(columns=["permno", "date", "adjclose", "tot_ret", "vol", "mktcap"],
               start="2010-01-01", end="2020-12-31", float32=True)   # 推荐：按需取列
for batch in iter_crsp(batch_size=2_000_000):   # 内存受限时的全量扫描
    ...
```

不要自己写 CSV/parquet 解析逻辑，一律走 data_loader；需要新能力就扩展它。

## 5. 环境

- Windows + Git Bash。**Python 用 `py` 命令**（3.14.4）；`python` 是 Microsoft Store 别名，不可用。
- 已装：pandas 3.x、pyarrow、numpy、openpyxl；未装 polars。pip 安装无需确认，npm 安装需先征得负责人同意。
- pandas 3.x 注意：字符串列 dtype 不再是 `object`，判断用 `dtype.kind` 而非 `== object`。
- 内存 32GB：全列 float64 加载约 7GB 可行，但日常优先列裁剪 + `float32=True`。

## 6. 必须遵守的规则

- **数据绝不 commit / push**（CRSP/TAQ 授权限制 + 超 GitHub 文件大小限制）；仓库保持私有。
- 回测严防前视：t 日收盘生成的信号只能用到 ≤ t 的数据，收益从 t 持有到 t+1；用 `tot_ret` 计入退市。
- 提交信息用简洁英文祈使句；只提交代码与文档，提交前 `git status` 确认没有数据文件混入。
- 重大方向性决定（策略类型、调仓频率、股票池、成本假设）先问负责人，不要擅自定。
- **每次工作结束后更新本文件**：第 3 节追加已完成工作、第 7 节刷新当前状态与下一步（负责人 2026-11-13 明确要求）。

## 7. 当前状态 / 下一步

- 数据加载与 vectorbt 回测流水线已跑通（动量示例，结果见第 3 节）。
- 因子调研三轮完成；数据获取清单已交负责人（P0 免费 / P1 WRDS / P2 放弃）。
- 等负责人确认：① WRDS 订阅清单；② 第一批因子圈定（未圈定则按「零数据+免费」组合开工：残差动量/Comomentum/行业领先滞后/PS 流动性 beta + Lazy Prices/内部人/短仓/SVI）。
- 下一步：搭单因子检验流水线（RankIC/ICIR、十分组、市值中性化、含成本）→ 组合回测。
- AGENT.md、backtest_momentum.py、.gitignore 已提交并推送（2026-11-13，负责人确认）。
- 接手时先 `git log` 看最新进展，再更新本文件的第 3、7 节。