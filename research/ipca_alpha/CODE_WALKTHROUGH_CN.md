# 完整代码路径

| 步骤 | 原脚本及关键函数 | 输入 → 输出 | 验收办法与失败模式 |
|---|---|---|---|
| 数据 | research/ipca_alpha/audit_data.py；data_adapter.bind | 最新 CRSP、FF、Compustat → 源清单和生产适配 | 路径、模式、版本、哈希；错误环境或 junction 会阻断 |
| 身份 | data_loader.merge_comp_crsp；formation_gvkey_repair.audit/repair/validate | 生效链接与财报 → 形成时公司身份 | 重复键、未来可用日、陈旧报告 |
| 特征 | characteristics.all_chars_ext/build_panel/standardize；factors.raw_momentum | 形成宇宙与年报 → 当月 L18 | 日期缺口、donor 非同月、空价格工具 |
| 原面板收益 | phase2_panel.main；factor_eval.forward_returns_delayed；freeze_return_eligibility.audit_crossings | 滞后执行及退出日、日收益、RF → A/B；同时保留 M0–M5 | 交易日 off-by-one、跨期退市附着、丢行或双扣 RF |
| IPCA | estimate_panel_ipca.estimate；l18_core.gamma_solve/identify/fit | 有效标签及工具 → Q/W/N、Gamma、F 与 SSE | 固定点、矩阵秩、原起点、维度和拟合保持 |
| 自然月 | portfolio_alpha_phase7_2/run.py:75 labels | Panel A 工具、同月交易日及事件 → 标签 | 不能以旧窗口标签替换自然月 |
| 因子和 HAC | 同文件 main 和第150行 regression | 冻结训练 Gamma、评价截面和 P03 → K5/K6 因子、B/C 回归 | 校验130月、同月复利、L4/6/12 |
| 联合推断 | run_phase41_kps.py、run_phase42_block.py、run_phase5_robustness.py | 非受限残差矩与冻结设计 → W_alpha 零分布 | 全月抽取、权重、种子、失败和压力计数 |
| 两阶段 | phase7_4_to_7_6/bootstrap.run_draw/stage/results | 训练与评价的月份数组 → Gamma、因子和复制统计 | 每个 L 固定 2,000 正式槽位，检查点按100分批 |
| 归因与稳定 | attribution.build/model/p02；stability.time_windows/effects | P03/P02 账本和持有路径 → 同窗分腿、滚动、子期和部分删除 | 加总、共同资本和完整留出覆盖 |
| 发布检查 | phase7_4_to_7_6/validate.main 与 finalize.main | 冻结表 → QA 与手册、图 | 每项误差、产物签名与历史 Gate 状态 |

以下三行摘自 l18_core.identify 的实际源码，显示 QR 与时间因子反向变换：

```python
B,R=np.linalg.qr(G[:,:K]);F=R@F
if G.shape[1]>K:
 a=G[:,K].copy();projection=B.T@a;F=F+projection[:,None];a=a-B@projection
```

运行命令见 reproduction_manual_cn.md。逐函数原代码位置、参数和函数内调用见 CODE_FUNCTION_INDEX.csv，CLI 及文件依赖查 03_code_execution_map.csv，原文件逐字节副本见 source_snapshot。独立备验从 scripts/verify_archive.py 进入。
