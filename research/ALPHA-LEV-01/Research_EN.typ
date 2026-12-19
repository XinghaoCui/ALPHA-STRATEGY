#let cn=false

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
#v(17mm)
#text(font:label,fill:blue,weight:600,tracking:1.2pt,size:11pt,"ALPHA LAB    /    RESEARCH SERIES                                       LEV–01")
#v(17mm)
#text(font:book,weight:600,size:37pt,fill:ink)[The financing limit on alpha]
#v(7pt)
#text(font:body,size:15pt,fill:grey,"How much risk can a diversified equity portfolio put to work?")
#v(12mm)
#line(length:100%,stroke:1.4pt+lav)
#v(7pt)
#lead("Consider two investors who submit the same USD 89 million stock order. One has USD 100 million in equity. The other has half that equity and twice the target exposure per dollar. They get the same initial fills. Only the second investor comes to rely heavily on financing.")
#chart("02_cal")
#lead("Our decision is to leave R1 unchanged. Modest scaling increased compounded returns in the historical simulation. The strongest case for scaling depends on changing the tradable portfolio and arranging for securities delivery in advance.")
#note("ALPHA LAB     /     DECEMBER 2026     /     CAPITAL ALLOCATION RESEARCH")
#note("February 2015 through November 2025. All results are retrospective. Formation targets and P5 are research implementations. No live trading or prime broker account is represented.")

#pagebreak()
#section("01    /    THE INVESTOR’S DOLLAR","The economics of identical orders")
#lead("At inception, USD 50 million at 2× and USD 100 million at 1× both instruct USD 88.95 million in stocks. Both fill USD 78.19 million over five sessions. The account with less equity then compounds on a smaller denominator.")
#tab(6,"Initial equity","Target","Net CAGR","Daily drawdown","Mean debit","Completion","USD 100m","1.0×","7.07%","−3.25%","0.00%","82.73%","USD 50m","2.0×","12.01%","−6.53%","22.74%","80.29%")
#note("Formation targets. Mean debit is the average daily funding requirement divided by same-day equity. Completion uses aggregate reference dollars. Starting strategy notionals match. Subsequent notionals drift.")
#pair([#sub("What is already levered?")
R1 combines a 90% allocation to a long–short book with a 10% market allocation. At the investor level, long stocks average 42.11% of equity and shorts 44.15%. Index futures add 4.28% of notional. The resulting 1.0055× average gross varies from 0.8855× to 1.1350× across months.

The signed notional is 12.24%. Estimated beta at formation averages 0.094. The market coefficient in a six-factor regression of realized returns is 0.123. The measures ask different questions.],[#sub("Why borrowing starts later")
Net cash of 92.04 cents includes the short proceeds. Collateral and futures restrictions account for 51.20 cents, leaving model free cash of 40.84 cents. The 13.37-cent minimum margin includes a haircut on long stock. Deducting the full amount again would count restrictions twice.

There is no cash loan in the reference months. An investor can expand risk before drawing a material loan. A change in the terms on restricted cash can be expensive even then.])
#chart("01_capital")

#pagebreak()
#section("02    /    THE RETURN TO RISK","A positive growth premium with a cost")
#lead("At USD 100 million, raising the target from 1× to 1.5× added 2.37 percentage points to compound growth. The paired 95% block interval is 1.41 to 3.49 points. The estimated Sharpe difference is −0.027, with an interval of −0.061 to 0.009.")
#chart("12_inference")
#pair([#sub("Three rungs of the comparison")
The frozen monthly reference compounded at 7.66%, with a Sharpe ratio of 1.80. A five-day simulation using formation targets delivered 7.07% at 1×. Applying the same execution and financing rules at 1.5× delivered 9.44%. The last comparison holds the account design fixed.

The formation handoff for net issuance differs from the reference in 87 months. That difference predates leverage. We do not assign the entire gap between the monthly and daily books to slippage.],[#sub("The unit of scarce capital")
Annual excess return per gross dollar fell from 5.08% to 5.01%. Excess return divided by equity tied up fell from 7.86% to 7.82%. A bigger balance sheet earned more in dollars while the marginal return to exposure declined.

At 1.5×, volatility rose by a factor of 1.48 and gross exposure averaged 1.43×. Realized risk, target scale and borrowing have no reason to move in lockstep. Free cash runs out before the stock financing line does.])
#note("Six-month circular pairs, 4,000 draws. All periods have been used in research. Confidence intervals condition on the selected signal, model and account. Cross-strategy comparisons are exploratory.")

#pagebreak()
#section("03    /    IMPLEMENTATION","Trading changes the book you own")
#chart("06_capacity")
#pair([#sub("Waiting can help and hurt")
The 1.5× investor fills 58.72% in one day, 78.06% in five and 83.80% in ten. Net CAGRs are 9.03%, 9.44% and 9.65%. The adverse signed move from formation to execution totals USD 1.47 million over the five-day paths and USD 4.69 million over the ten-day paths.

The price of waiting can rise even as the account improves. A longer schedule acquires more of the target book. These runs cannot identify a pure alpha half-life.],[#sub("Buying execution certainty")
P5 shifts weight among stocks while preserving the original side totals and beta budgets at the design scale. We reuse the validated USD 100 million projection. The trading book is allowed to drift with NAV.

At 1.5×, completion improves to 98.67%. Growth falls by 69 bp to 8.75%. P5 incurs USD 142 million of aggregate unfilled requests, including USD 118 million without a positive volume estimate during the full window. Requests can recur across months.])
#tab(5,"USD 100m, five days","Realized gross","CAGR","Worst fill","Worst exit","Formation targets, 1×","0.97×","7.07%","72.18%","87.62%","Formation targets, 1.5×","1.43×","9.44%","65.44%","84.11%","P5, 1×","1.01×","6.50%","97.80%","99.04%","P5, 1.5×","1.51×","8.75%","97.75%","98.92%")
#note("Worst exit is the minimum five-close liquidation fraction from first-session inventories. Each completion denominator belongs to the requested book. A projected order can be much easier to fill.")

#pagebreak()
#section("04    /    FINANCING","Borrowing cash is only one charge")
#lead("At 1.5× the account needs a loan of just 0.30% of equity on average and 12.34% at the peak. The main economic charge is borrowing securities. At 2× the average cash debit reaches 20.36% of equity.")
#chart("08_costs")
#pair([#sub("What the spread buys")
Annualized gross return on executed positions is 11.16% at 1.5×. Stock fees take 57.38 bp, impact 22.92 bp and stock loans about 118 bp, including unresolved delistings. Financing adds just 0.15 bp above the risk-free carry embedded in net cash.

A 400 bp funding spread cuts 2× CAGR from 11.66% to 10.88%. Tripling borrow charges takes it to 8.35%. Paying 100 bp less on restricted short principal takes it to 10.73%. These are contract sensitivities.],[#sub("A deliberately costly convention")
The base implementation layers a 10 bp explicit stock charge onto square-root impact. The legacy auction case used no incremental explicit stock fee. At 1.5× the latter treatment raises annual arithmetic return from 9.15% to 9.72%. Removing impact alone raises it to 9.38%.

At 1.5× the frictionless reference proxy earns 12.12% and its linear-fee version earns 11.44%. Exposure drift and formation timing account for part of the remaining gap. A historical fee estimate may already include impact.])
#note("A separate gross return on executed positions adds back explicit ledger expenses to each month, with inventory and timing held fixed. Counterfactual fee runs compound independently.")

#pagebreak()
#section("05    /    DYNAMIC ALLOCATION","Lower volatility can coexist with greater funding risk")
#chart("09_wealth")
#pair([#sub("A fair hurdle for timing")
An exponentially weighted daily variance estimate sets next month’s multiplier. The 6% risk target hits a 2× ceiling in 71 months. The strategy averages 1.749×. Its fixed comparator uses that full-history mean solely to measure the value of timing.

EWMA reduces annual volatility from 5.07% to 4.62%. Growth declines from 10.58% to 9.58%. The interval for the difference spans −2.54 to 0.15 percentage points. We find little reason to pay for the additional trading.],[#sub("A different risk budget")
Annual two-way turnover rises from 6.57 to 6.81 times equity. Mean debit rises from 6.81% to 11.89%. In a common collateral shock, 75 first-day inventories fall short versus 48 for the fixed comparator.

Exposure changes matter at the wrong time. On the unlevered excess stream, realized timing contributes −87 bp annualized, near the third percentile of circular rotations. That calculation is a descriptive placebo and does not reprice orders.])
#tab(5,"Rule","Average multiple","CAGR","Gap vs matched","95% range, pp","Realized volatility","1.740","9.69%","−0.85 pp","−2.34 to 0.25","EWMA","1.749","9.58%","−1.01 pp","−2.54 to 0.15","Smoothed","1.690","9.64%","−0.68 pp","−1.88 to 0.18","Quarterly","1.742","10.12%","−0.44 pp","−1.52 to 0.40")
#note("Trailing 63 sessions, decay 0.94. Monthly unless specified. A separate 5% drawdown trigger never binds on the USD 100m signal account. Evidence for that rule is absent.")

#pagebreak()
#section("06    /    FUNDING LIQUIDITY","When two manageable shocks coincide")
#lead("A 5% decline in longs, market and futures combined with a 15% increase in short prices causes no immediate shortfall at 2×. Raising the stock haircut to 35% alone causes five. Applying both shocks causes 122.")
#chart("10_stress")
#pair([#sub("The collateral channel")
Shorts hurt twice. The liability grows just as the lender requires more collateral per dollar. Long collateral simultaneously shrinks. The gap appears in 16 first-day observations with a 25% haircut, compared with 122 at 35%. The corresponding count at 1.5× and 35% is zero for the formation book and one for P5.

Moving the 2× test to day five or ten gives 120 and 96 shortfalls. Each is a new inventory snapshot. These counts estimate exposure to the scenario, not its probability.],[#sub("Forced sales consume cash")
At one fifth of normal depth and three times the impact coefficient, forced liquidation at 2× lasts 2.92 sessions on average across all starts. The worst ten-day loss reaches 20.25%. Temporary settlement reserves can make initial funding needs worse as positions fall.

The exercise permits an emergency bridge. No lender has agreed to it. Even without the imposed shock the 3× formation book runs short on ten days, by as much as USD 53.9 million. A positive equity margin alone misses every one.])
#note("First session of each month. Prices are held at the shocked marks during the ten-day unwind. The simulation uses a two-session reserve and a 5% restoration buffer. No lender default recovery is assumed.")

#pagebreak()
#section("07    /    PORTFOLIO CONSTRUCTION","A large sleeve can diversify the book")
#chart("11_sleeves")
#pair([#sub("An economic use for diversification")
The four contributions have a combined stand-alone volatility 1.86 times the volatility of their sum. The model sleeve commands 62.45% of the active budget yet accounts for 18.94% of active variance. Its correlations with the other sleeves range from −0.111 to 0.004.

Only June and December 2017 produced losses in all four active contributions. Two observations say little about joint tail dependence. A single financing agreement can still force all sleeves to sell.],[#sub("The cost of changing the mix")
Dropping the model exposure without redeploying capital lowers the Sharpe ratio by 0.38 at 1.5×. The sleeve is also the most demanding at the margin. A central difference implies 30.78 points of occupied equity per unit of its multiplier, against 7.39 for Core.

Borrow and trading charges absorb 30.8% of the IBES6 gross contribution. Cross-netting changes those costs. An attribution to one sleeve cannot be priced as a separate balance sheet.])
#tab(5,"USD 100m at 1.5×","Net CAGR","Sharpe","Daily drawdown","Completion","Uniform scaling","9.44%","1.625","−4.92%","78.06%","Inverse sleeve risk","9.23%","1.588","−5.22%","78.58%","Liquidity tilt","9.39%","1.628","−4.82%","78.74%")
#note("The alternatives redistribute the active budget using 24 prior months of normalized contributions or lagged name capacity. Neither replaces the frozen weights. Risk shares use the original active contributions.")

#pagebreak()
#section("08    /    CAPACITY","The last security sets the delivery test")
#lead("A fund can exit 99% of its stock book and still owe the wrong security. Under a three-session deadline, the first possible ordinary settlement is already late in 31 of 130 snapshots.")
#pair([#sub("Separating data gaps from scarcity")
We recall the short with the highest position relative to volume, reserve half the close capacity for cover and disallow replacement loans. An unavailable volume estimate ranks first. This affects 129 months in each of seven independently checked accounts.

A second test picks the hardest short with valid volume. At USD 50 million and 1.25× P5, the investor delivers USD 162,305 against USD 1.23 million requested across the 130 separate tests. All fall short. Two extra days still leave 128 failures. A worst-name test cannot measure actual recall incidence.],[#sub("A conditional research range")
P5 at USD 1m, 10m and 50m clears the operating, target-size, exit and combined-shock screens at 1× and 1.25× before requiring recalls. At USD 100m the 1.25× case misses 99% exit by 0.88 bp and exceeds the size guideline in ten months.

At USD 50m, moving to 1.25× adds 1.13 points of compound growth, with a paired interval of 0.65 to 1.71. Daily drawdown expands from 3.55% to 4.42%. The higher target deserves consideration only with delivery arrangements in place.])
#tab(6,"P5 equity","Target","CAGR","Exit floor","Size exceptions","Stress calls","USD 50m","1.00×","6.53%","99.05%","0","0","USD 50m","1.25×","7.66%","99.05%","0","0","USD 50m","1.50×","8.80%","99.06%","0","1","USD 100m","1.00×","6.50%","99.04%","0","0","USD 100m","1.25×","7.63%","98.99%","10","0","USD 100m","1.50×","8.75%","98.92%","46","1")
#note("Size exceptions count months in which at least one target exceeds 1.875% of lagged volume. The study screen also requires 95% completion overall, at least 90% in every month, nonnegative end-day headroom, 99% exit and full delivery. No tested path meets it.")

#pagebreak()
#section("09    /    PRICING","An alpha estimate has a capital base")
#tab(6,"Account","FF6","95% interval","A5R","B5R","Combined","R1","3.34%","1.61–5.06","4.10%","4.17%","2.65%","Formation 1×","2.73%","1.06–4.40","3.58%","3.65%","2.10%","Formation 1.5×","3.90%","1.44–6.37","5.18%","5.28%","2.96%","P5 1.5×","3.31%","0.83–5.79","4.60%","4.74%","2.39%","P5 USD 50m 1.25×","2.80%","0.73–4.88","3.88%","4.00%","2.03%")
#note("Annualized monthly intercepts. FF6 intervals in percentage points use Newey–West lag 5. Combined includes FF6, A5R and AP10_B. Simulations use USD 100m unless stated.")
#pair([#sub("Scaling the residual")
The 1.5× intercept of 3.90% amounts to 2.60% per target unit, below 2.73% at 1×. The FF6 market slope rises from 0.126 to 0.190. More residual dollars need not indicate improved forecasting.

Restricted IPCA factors use L36 Filled36 and IFill. The six-factor production risk model serves a different function. Contemporaneous IPCA and tree factors enter only the return regressions. All three evaluations share underlying equity data.],[#sub("A choice of objective")
At relative risk aversion 50, the highest monthly power-utility certainty equivalent in the USD 100m grid is 5.07% at 1.25×. At 25 it occurs at 2.5×. Maximizing realized compound growth alone selects a funding failure.

The 1.5× book compounded at 5.72% through 2019 and 12.63% thereafter. Excluding 2021, growth was 7.75% against 5.97% for 1×. This is sensitivity to a strong year, not independent validation.])
#sub("What a committee can conclude")
The historical portfolio rewarded extra exposure. Execution and funding absorb an increasing share of that reward. A modest fixed multiplier is the cleaner research benchmark. Keep the current mandate unchanged until the desk can document borrow replacement, committed debits, settlement credit and transfers between stock and futures accounts.

#note("The worst daily return at 1.5× was −2.20% on 9 November 2020. The worst month, September 2019, lost 1.67%. The bottom 5% monthly mean was −1.44%. Only one of the seven worst equity-market months also ranked among the portfolio’s worst seven.")

#pagebreak()
#section("10    /    METHODS","An account that reconciles")
$ V = C + L - S + M + R - P $

$ H = V - M - R - m (L + S + B) - 0.10 abs(F) $

$ Q = C + (1-m)L - (1+m)(S+B) - 0.10 abs(F) - U $

#pair([#sub("The ledger")
Net cash C includes restricted proceeds and is already net of the debit. L and S are positive market values. M is a funded market asset. R and P record open delisting claims and obligations. B is unreleased borrow. F is signed futures notional. U reserves settlement cash.

We mark inventory before trading, carry split-adjusted quantities, recognize terminal value once and release collateral separately. Opening net cash earns the daily risk-free rate. The debit pays a further 50 bp. Borrow tiers are 50, 150 and 350 bp. Futures roll costs 20 bp a year.],[#sub("The clock")
Prior close instructions use the median of the last 20 valid dollar-volume observations. Open and close limits are 0.10% and 0.75% of that measure. The schedule allocates remaining shares in proportion to the remaining weights of 40, 25, 20, 10 and 5 percent. The open receives one tenth of the daily plan.

Unfilled inventory carries into the next month. Unused orders expire. The day-end funding check can trigger sales only on the following session. The rule assumes funding through the close. Snapshot stress tests do not feed back into historical decisions.])
#sub("Scope of the audit")
Across 267 paths, the account audit covers 727,308 daily records. A separate NumPy reconstruction checks positions, fills, exits and deliveries on seven paths. A second statistical implementation checks selected alpha estimates. Source signatures, diagnostics and reproducibility instructions accompany this paper. The exercise does not validate vendor vintages, broker contracts or intraday auction depth.

#note("Sources include R1 8ea0bd0 A0 V10, SYNTH01, Task03 M34 and Capacity V2, L36 FINAL and APV2. Theoretical context follows Markowitz (1952), Brunnermeier and Pedersen (2009), and Moreira and Muir (2017). See SOURCES.md for provenance and bibliography.")
