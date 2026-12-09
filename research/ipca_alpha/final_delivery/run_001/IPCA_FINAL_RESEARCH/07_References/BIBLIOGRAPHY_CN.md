# 公共文献与研究可追溯性

## 直接方法
- Bryan T. Kelly, Seth Pruitt, and Yinan Su (2019), Characteristics are covariances: A unified model of risk and return. Journal of Financial Economics 134(3), 501–524. [发表元数据](https://asu.elsevierpure.com/en/publications/characteristics-are-covariances-a-unified-model-of-risk-and-retur/)
- 同作者 (2018), NBER Working Paper 24540, DOI 10.3386/w24540。历史工作稿与发表版实证数字可能不同。[NBER](https://www.nber.org/papers/w24540)
- 作者 2024 年勘误涵盖 KPS 表 7、表 14 及矩表达式。本文采用项目独立的 L18 构造，按明确矩公式验证。[勘误](https://sethpruitt.net/jfe2019_corrigendum.pdf)
- Eugene F. Fama and James D. MacBeth (1973), Risk, Return, and Equilibrium: Empirical Tests. Journal of Political Economy 81(3), 607–636.[期刊](https://doi.org/10.1086/260061)
- Whitney K. Newey and Kenneth D. West (1987), A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix. Econometrica 55(3), 703–708.[期刊](https://doi.org/10.2307/1913610)
- Dimitris N. Politis and Joseph P. Romano (1992), A Circular Block-Resampling Procedure for Stationary Data. In Exploring the Limits of Bootstrap, John Wiley, pp. 263–270. DOI 未核验。[作者出版目录](https://mathweb.ucsd.edu/~politis/DPpublication.html)

## 数据、软件和背景
- [CRSP 官方数据手册入口](https://indexes.morningstar.com/research-data-products/document-library)。本地 CRSP Daily Manual v10 的原文件哈希见数据清单。CIZ 派生规则以实际 SQL、清洗代码及文件为准。
- [WRDS CIZ 获取说明](https://wrds-www.wharton.upenn.edu/documents/2084/Webinar.pdf)。Compustat 数据与链接的精确版本来自本地审计源。
- [IPCA 0.6.7](https://pypi.org/project/ipca/0.6.7/) 与 [源代码](https://github.com/bkelly-lab/ipca)。自定义识别和批量因子求解另有项目源码，非论文软件默认设置。
