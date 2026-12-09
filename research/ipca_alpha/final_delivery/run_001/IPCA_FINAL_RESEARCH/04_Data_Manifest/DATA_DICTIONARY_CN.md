# 数据字典

L18_DEFINITION_REGISTRY.csv 逐列登记经济变量、原表、原始字段、公式、单位、时间、滞后、缺失政策和变换。股票特征工具为 18 项加一列常数。面板键为形成日及 PERMNO。CRSP 日频键为 PERMNO 与 date，tot_ret 是含可能嵌入退市分量的日收益，rf 为小数。Compustat 年季报候选键为 gvkey 与 datadate，财报可用日与 formation 独立。PERMNO/GVKEY 有效期不可用永久单键取代。Link 的闭合边界另依历史规则。

P03 总资本净收益 total_net 含交易损益及净资本项目，excess_total = total_net − rf。自然月评价使用实现月份，旧标签使用排定成交日的半开区间。量纲统一为收益小数，报告中 1 bp=0.0001。DATA_CATALOG.csv 含实际字段类型、覆盖区间、候选键的重复数及取证错误。
