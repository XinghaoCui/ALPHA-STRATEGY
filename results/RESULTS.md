
## Long-short + market hedge (top3000, EW, 2026-11-14)
Hedge = synthetic index-futures short (beta rolling 36m, past-only). Proxy, not real futures.
|               |   ann |   sharpe |    mdd |   calmar |
|:--------------|------:|---------:|-------:|---------:|
| LS_gross      | 0.143 |    0.608 | -0.734 |    0.195 |
| LS_net        | 0.132 |    0.563 | -0.738 |    0.179 |
| LS_hedged_net | 0.172 |    0.807 | -0.666 |    0.258 |
| market(mktrf) | 0.082 |    0.526 | -0.514 |    0.159 |

## Behavioral overnight-reversal factors (top3000, win21, 2026-11-14)
Orientation: factor=-ON (long low-ON/short high-ON); positive IC/LS = anomaly pays. M=monthly, W=weekly rebalance. Market-wide mean by calendar gap (bp):
|                |   mean_overnight_bp |   mean_intraday_bp |
|:---------------|--------------------:|-------------------:|
| long_gap(>=3d) |               10.33 |             -10.61 |
| normal(1d)     |                8.42 |               4.91 |

| factor    | freq   |   months |    IC |   IC_t |   IC_neu |   LS_ann |   LS_sharpe |   net_ann |   net_sharpe |   turnover |
|:----------|:-------|---------:|------:|-------:|---------:|---------:|------------:|----------:|-------------:|-----------:|
| f_on      | M      |      310 | 0.016 |  3.826 |    0.011 |    0.043 |       0.318 |     0.014 |        0.102 |      0.81  |
| f_gapw    | M      |      310 | 0.015 |  3.554 |    0.011 |    0.043 |       0.321 |     0.014 |        0.106 |      0.808 |
| f_lg      | M      |      310 | 0.01  |  2.124 |    0.006 |    0.024 |       0.186 |    -0.006 |       -0.045 |      0.821 |
| f_it      | M      |      310 | 0.008 |  1.511 |    0.011 |    0.034 |       0.177 |     0.006 |        0.029 |      0.785 |
| f_oni     | M      |      310 | 0.001 |  0.246 |   -0.003 |   -0.008 |      -0.047 |    -0.037 |       -0.227 |      0.809 |
| f_on_wk   | W      |     1352 | 0.007 |  3.657 |    0.005 |    0.017 |       0.117 |    -0.04  |       -0.279 |      0.362 |
| f_gapw_wk | W      |     1352 | 0.006 |  2.699 |    0.003 |    0.011 |       0.076 |    -0.048 |       -0.326 |      0.377 |
