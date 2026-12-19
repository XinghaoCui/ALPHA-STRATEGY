#let cn=true

#let ink=rgb("#283D65")
#let blue=rgb("#5271D6")
#let grey=rgb("#475978")
#let lav=rgb("#BDB2FF")
#let pale=rgb("#F5F5FA")
#let book=("EB Garamond","Source Han Serif SC")
#let body=("Libertinus Serif","Source Han Serif SC")
#let label=("Source Sans 3","Microsoft YaHei")
#set page(paper:"a4",margin:(x:21mm,top:20mm,bottom:21mm),footer:context [
  #set text(font:label,fill:grey,size:8pt)
  ALPHA LAB    #h(6pt) / #h(6pt) LEV–01 #h(1fr) Capital efficiency   #h(14pt) #counter(page).display()
])
#set text(font:body,fill:rgb("#292933"),size:11pt,lang:if cn {"zh"} else {"en"})
#set par(leading:if cn {0.88em} else {0.65em},justify:true,spacing:0.83em)
#show math.equation: set text(font:"Libertinus Math",fill:ink)
#let section(k,t) = {
  text(font:label,weight:600,size:9pt,fill:blue,tracking:0.65pt,k)
  v(7pt)
  text(font:book,size:21pt,weight:600,fill:ink,t)
  v(6pt)
  line(length:100%,stroke:0.85pt+lav)
  v(7pt)
}
#let sub(t) = block(above:10pt,below:8pt,text(font:book,size:13pt,weight:600,fill:ink,t))
#let note(t) = block(above:11pt,below:11pt,{set par(leading:.5em,justify:false);text(font:label,size:9pt,fill:grey,t)})
#let lead(t) = block(above:6pt,below:12pt,{set par(leading:0.73em);text(font:body,size:12pt,fill:ink,t)})
#let chart(n) = block(above:14pt,below:14pt,image("figures/"+n+".svg",width:100%))
#let pair(a,b) = grid(columns:(1fr,1fr),gutter:8mm,a,b)
#let tab(n,..args) = block(above:12pt,below:12pt,{
 set text(size:10pt)
 set par(leading:0.5em)
 table(columns:(1fr,)+ (auto,)*(n - 1),align:(x,y)=>if x==0 {left} else {right},stroke:none,inset:(x:4pt,y:5pt),table.hline(stroke:.8pt+ink),..args.pos().enumerate().map(((i,v))=>if i < n {table.cell(fill:pale,text(font:label,size:9pt,fill:ink,v))} else {v}),table.hline(stroke:.7pt+ink))
})
#section("ALPHA LAB    /    LEV–01                                     决策摘要","保留正式 R1，暂不增加杠杆")
#lead("历史上，增加风险预算可以提高绝对收益。资金占用、未成交库存和借券召回使这一收益难以完整兑现。267 条模拟路径中，没有一条通过含召回交付的严格筛选。")
#chart("12_inference")
#pair([#sub("正式组合有多少隐含杠杆")
按净值 100 元计，主动股票多空合计 86.27 元，市场资产 10 元，期货名义 4.28 元。平均总名义约 1.0055 倍，月账现金借款为零。

正式净复合增长 7.66%，年化波动 3.02%，夏普 1.80。含交易约束的模拟独立开账。],[#sub("可汇报的三个判断")
1 亿美元、原目标从 1 倍到 1.5 倍，净复合增长从 7.07% 到 9.44%，成交率从 82.73% 到 78.06%。

动态调仓降低波动，却提高平均借款。2 倍遇到价格与保证金联合冲击，130 个快照中 122 个出现资金缺口。])
#sub("可保留的研究选项")
P5 分腿重配、5,000 万美元、固定 1.25 倍。相对同方案 1 倍，历史复合增长多 1.13 个百分点。即使只测试有成交额记录的最难券，召回仍未通过。真实券源、资金授信和交割条款决定能否采用。

#note("全期为重复开发历史。以上是条件模拟和冻结参考账的结果。原状态 GA03 NOT_PASSED，生产与交易权限无变化。")

#pagebreak()
#section("REPORT    /    可直接纳入报告的正文","多策略组合的资本配置价值")
R1 的低波动为增加风险预算提供了空间。就投资者持有的全部资本而言，90% 的主动配置对应 42.11% 的股票多头和 44.15% 的股票空头。计入市场资产和期货后，平均总名义接近净资产，冻结月账无现金借款。空头所得受限，持有低净敞口并不意味着能够等额提取现金。

#tab(6,"1 亿美元原目标","复合增长","年化波动","夏普","五日成交","最差五日退出","1 倍","7.07%","2.96%","1.65","82.73%","87.62%","1.25 倍","8.26%","3.66%","1.64","80.34%","86.12%","1.5 倍","9.44%","4.37%","1.62","78.06%","84.11%","2 倍","11.66%","5.76%","1.59","73.74%","80.54%")
在 2015 年 2 月至 2025 年 11 月的逐券模拟中，1.5 倍相对 1 倍的年复合增长差为 2.37 个百分点，六个月区块配对区间为 1.41 至 3.49。两组净夏普的差值区间覆盖零。更高收益伴随较高波动、较深回撤和较低成交率。原目标在 1.5 倍时只完成约八成需求，无法把该账户的回报解释成完整目标的回报。

#chart("06_capacity")
#note("资料来源　ALPHA-LEV-01，metrics、paired、gates。P5 为既有 1 亿美元分腿重配权重。与原目标分别计算成交分母。")

#pagebreak()
#section("REPORT    /    可直接纳入报告的正文","资本结构使市场风险重新集中")
#lead("固定杠杆控制较容易解释。在同等平均目标倍数下，波动率调整降低了历史波动，但借款需求上升，复合增长没有提高。")
#chart("10_stress")
价格风险与融资条件相互影响。2 倍原目标在多头及指数下跌 5%、空头标的上涨 15% 的情景下，没有首日库存出现资金缺口。单独把股票保证金提高到 35% 时有 5 个。两者叠加后出现 122 个。资金压力取决于同一时点的价格、库存和抵押条件，单看历史波动很难判断。

在 5,000 万美元、P5 权重与固定 1.25 倍条件下，年复合增长为 7.66%，五日成交率约 98.78%，最差五日退出为 99.05%。这个结果支持将其用于有条件的资本安排讨论。若按三日交付期限测试最难回补的证券，该方案仍有交付缺口。缺少可核验的备用券和结算安排时，保留原策略配置更稳妥。

#note("研究区间已被重复使用。压力次数基于每个实现月首次成交后库存，不是实际发生的追保次数。收益比较不构成独立样本外检验。")

#pagebreak()
#section("PRESENTATION    /    可选第 1 页内容","净值增长与成交率朝相反方向变化")
#lead("1 亿美元账户从 1 倍升至 1.5 倍，复合增长提高 2.37 个百分点，原目标成交率下降 4.67 个百分点。")
#chart("03_return")
#sub("图旁文字")
固定倍数提高净收益，同时把最大回撤由 3.25% 放大到 4.92%。P5 把 1.5 倍成交率提高到 98.67%，对应的年复合增长比原目标低 0.69 个百分点。

#sub("口头说明")
先说明图中纵轴是算术年化收益。复合增长另用逐月净值计算。原目标和分腿重配方案各自从空仓开始，不能把重配的高成交率和原目标的高收益拼为一条业绩。高倍数尾端出现资金缺口，不能当作可执行点。

#note("配图　03_return.svg 或 06_capacity.svg。证据　frontier、metrics、paired。")

#pagebreak()
#section("PRESENTATION    /    可选第 2 页内容","平稳收益下仍有交割和融资风险")
#lead("动态风险配置降低年化波动 0.45 个百分点，却将平均借款占净值的比例从 6.81% 提高至 11.89%。")
#chart("09_wealth")
#sub("图旁文字")
历史平均目标倍数均为 1.749。EWMA 的年复合增长为 9.58%，固定对照为 10.58%。在相同的价格与保证金联合冲击下，出现资金缺口的月初快照分别为 75 和 48 个。

#sub("口头说明")
平静期可能正是动态账户把风险预算用满的时期。固定对照使用全期平均倍数，是检验择时贡献的统计工具。预先可选的是封顶与调整规则。证据支持继续使用固定配置作比较基准。

#note("配图　09_wealth.svg 与 10_stress.svg。证据　metrics、paired、shock_grid、placebo。")

#pagebreak()
#section("DEFENSE    /    答辩与证据索引","四个需要精确回答的问题")
#sub("正式组合的净值为什么接近一倍敞口？")
股票多空绝对值之和占主动资本的 95.85%。先乘 90%，加 10% 市场资产与 4.28% 期货绝对名义，得 100.55%。现金借款单独衡量。不能把净股票敞口 −2.04% 当成总风险。

#sub("既然有更高收益，为什么不选两倍？")
原目标两倍的历史年复合增长为 11.66%，五日成交率仅 73.74%。面对联合冲击，首日缺口数为 122。把历史最优收益当作准入标准会忽略现金和库存。

#sub("99% 退出为何仍不能兑现召回？")
退出比例按全书股票市值计，召回要求按指定证券计。初始交付窗口有 31 个月在普通交割下天然不足。排除成交额无效证券后，5,000 万美元的 P5 1.25 倍在 130 次指定证券压力测试中仍均不足。

#sub("复算能证明到什么程度？")
新账逐日轧平，另用独立程序复算七条路径的库存和交付。数据中的出借费、抵押和竞价深度都带有假设，不能推断真实授信或独立样本外表现。

#tab(2,"核验内容","results 目录中的证据","净值、头寸与成本","reference.csv · balance.csv · metrics.csv","回归、增长差、区块长度","alpha.csv · paired.csv · block_length.csv","订单与库存","months.csv · residual.csv · exit_check.csv","联合压力与交付","shock_grid.csv · valid_recall.csv · gates.csv","核验状态","audit.json · audit_paths.csv · anchor.csv")
#note("图表源文件保留 SVG、PDF、PNG。原始证券数据受许可约束。对第三方审查包执行 review.py 可复算核心结论。")
