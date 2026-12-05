# 双层窗口实验落盘独立复算

状态：通过。审计仅读取发布的 CSV/Parquet/JSON 与冻结 PB 基准，没有把 CRSP 加载成分析数据；原始输入仅流式哈希。

- status: `passed`
- manifest_sha256: `00e024f7f0a60b0ad7e758da07795831f121041ab0ef6b715f12b5bd99d7dd27`
- n_paths: `48`
- n_primary_paths: `16`
- n_months_per_path: `131`
- max_accounting_identity_abs: `2.609024107869118e-15`
- max_performance_stat_abs: `0.0`
- max_summary_abs: `1.734723475976807e-18`
- max_outer_weight_abs: `1.1102230246251565e-16`
- max_outer_risk_abs: `2.7755575615628914e-16`
- max_core_propagation_abs: `2.4424906541753444e-15`
- max_frozen_baseline_abs: `0.0`
- max_inference_abs: `0.0`
- crsp_loaded: `False`
- crsp_stream_hashed: `True`
