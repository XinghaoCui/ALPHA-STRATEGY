"""Build a single self-contained HTML dashboard of all backtest results.

Reads derived summaries + PNGs in results/ and emits results/dashboard.html with
inline CSS and base64-embedded images (no CDN, opens offline, committable).
Covers: T0 single-factor screen, IPCA risk model, idea-1 long-short + market hedge,
idea-2 behavioral overnight-reversal. Good AND bad results shown with interpretation.

Usage: py make_dashboard.py
"""
from __future__ import annotations

import base64
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"

CSS = """
body{font-family:-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;margin:0;
     background:#f5f6f8;color:#1c1e21;line-height:1.55}
.wrap{max-width:1080px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:26px;margin:0 0 4px} h2{font-size:20px;margin:0 0 8px}
.sub{color:#5f6368;font-size:13px;margin-bottom:22px}
.card{background:#fff;border:1px solid #e3e5e8;border-radius:10px;padding:20px 22px;margin:0 0 22px;
      box-shadow:0 1px 2px rgba(0,0,0,.04)}
.tag{display:inline-block;font-size:11px;font-weight:600;padding:2px 9px;border-radius:20px;margin-bottom:8px}
.good{background:#e6f4ea;color:#137333}.bad{background:#fce8e6;color:#c5221f}
.mix{background:#fef7e0;color:#b06000}.info{background:#e8f0fe;color:#1967d2}
table{border-collapse:collapse;width:100%;font-size:12.5px;margin:10px 0}
th,td{border:1px solid #e3e5e8;padding:5px 8px;text-align:right;white-space:nowrap}
th{background:#f1f3f4;font-weight:600} td:first-child,th:first-child{text-align:left}
img{max-width:100%;border:1px solid #e3e5e8;border-radius:6px;margin:8px 0}
.note{font-size:13.5px;color:#3c4043} .note b{color:#1c1e21}
.refs{font-size:12px;color:#5f6368} .refs li{margin:2px 0}
.kpi{display:flex;gap:14px;flex-wrap:wrap;margin:6px 0 2px}
.kpi div{background:#f8f9fa;border:1px solid #e3e5e8;border-radius:8px;padding:8px 14px;font-size:12px}
.kpi b{display:block;font-size:17px}
"""


def _fmt(col, v):
    if isinstance(v, (int,)) or (isinstance(v, float) and float(v).is_integer() and col in ("months",)):
        return str(int(v))
    if isinstance(v, float):
        if any(t in col for t in ("ann", "mdd", "vol", "turnover")):
            return f"{v*100:.1f}%"
        if col.endswith("_bp"):
            return f"{v:.2f}"
        return f"{v:.3f}"
    return str(v)


def table(csv: Path, index_col=0) -> str:
    df = pd.read_csv(csv, index_col=index_col)
    head = "".join(f"<th>{c}</th>" for c in df.columns)
    rows = []
    for idx, r in df.iterrows():
        cells = "".join(f"<td>{_fmt(c, r[c])}</td>" for c in df.columns)
        rows.append(f"<tr><td>{idx}</td>{cells}</tr>")
    return f"<table><tr><th></th>{head}</tr>{''.join(rows)}</table>"


def img(png: Path) -> str:
    b64 = base64.b64encode(png.read_bytes()).decode()
    return f'<img src="data:image/png;base64,{b64}" alt="{png.name}">'


def card(tag, tagcls, title, body):
    return (f'<div class="card"><span class="tag {tagcls}">{tag}</span>'
            f"<h2>{title}</h2>{body}</div>")


def main():
    cards = []

    cards.append(card("T0 screen", "mix", "Single-factor screen (top3000, monthly, 15bp/side)",
        table(RESULTS / "t0_factor_summary.csv") + img(RESULTS / "t0_raw_momentum.png") +
        '<p class="note">Only <b>raw 12-1 momentum</b> is strongly significant (IC t=3.82, net Sharpe 0.56) '
        'but its long-short suffers a <b>-74% crash</b> (2009). Residual momentum is weak (t=1.21 monthly, '
        '~0 daily); PS liquidity beta has no clean premium; short-term reversal has the right sign but '
        '86% turnover makes it cost-negative. Conclusion: one usable alpha (momentum) + one timing '
        'overlay (comomentum); the crash is the core risk to manage.</p>'))

    cards.append(card("IPCA risk model", "info", "IPCA latent factors (K=4; chars size,mom,rev,bm,gp; median-imputed)",
        table(RESULTS / "ipca_factor_stats.csv") + img(RESULTS / "ipca_factor_cumulative.png") +
        '<p class="note">In-sample fit: portfolio R²≈0.84, panel R²≈0.03. IPCA is a <b>risk / loading model, '
        'not an alpha engine</b>: the latent factors price the cross-section but are not themselves '
        'tradable alpha, and their signs/rotations are not identified across runs. Use it to estimate '
        'characteristic-driven betas and for risk decomposition / spanning tests, not as a standalone '
        'strategy. In-sample R² is optimistic.</p>'))

    cards.append(card("Idea 1 · hedge", "good", "Long-short momentum + synthetic index-futures market hedge",
        table(RESULTS / "longshort_hedge_stats.csv") + img(RESULTS / "longshort_hedge.png") +
        '<p class="note">US equities are shortable (Reg SHO locate+borrow), so long-short is feasible. '
        'Momentum LS net: Sharpe 0.56, MaxDD -73.8%. Its rolling market beta averages <b>-0.39</b> (the '
        'short leg is high-beta losers), so beta-neutralizing means a <b>LONG index-futures</b> overlay: '
        'hedged net Sharpe <b>0.81</b>, MaxDD -66.6%, Calmar 0.26. Hedging improves risk-adjusted return '
        'but does <b>not</b> remove the momentum crash (short-leg rebound is idiosyncratic) — target-vol / '
        'crash management is still required. This is a <b>proxy</b> hedge (mktrf); real options/futures '
        'hedging needs derivatives price data we do not have locally.</p>'))

    cards.append(card("Idea 2 · behavioral", "mix", "Overnight / trading-gap reversal (behavioral)",
        table(RESULTS / "behavioral_gap_descriptive.csv") +
        table(RESULTS / "behavioral_gap_summary.csv") + img(RESULTS / "behavioral_gap.png") +
        '<p class="note">The user\'s "long gap → price change" pattern <b>exists</b>: after weekend/holiday '
        'gaps the overnight return is elevated (+10.3bp vs +8.4bp) and the intraday return turns '
        '<b>negative</b> (-10.6bp vs +4.9bp) — sentiment expressed at the open, arbitraged intraday '
        '(Lou-Polk-Skouras 2019; Berkman 2012). Cross-sectionally, cumulative overnight return is a '
        '<b>reversal</b> signal: f_on IC t=+3.83 (passes Harvey-Liu-Zhu t≥3), size-neutral IC still +0.011. '
        'BUT the tradable decile spread is small vs turnover: monthly net Sharpe ≈0.10 (+1.4%/yr at 81% '
        'turnover); weekly net is <b>negative</b> (-4%/yr). The gap-length-only variant is weaker (t=2.1). '
        'Verdict: <b>statistically real, economically marginal/negative after 15bp costs</b> at monthly/weekly '
        'horizon in top3000 — needs daily horizon + cheap open execution, or use as a small tilt. '
        'Cumulative IC rises steadily while net LS stays flat: the signal is real, the money is not.</p>'))

    refs = """<ul class="refs">
<li>Kelly, Pruitt & Su (2019 JFE) — IPCA. [IPCA]</li>
<li>Giglio, Kelly & Xiu (2020) — factor models / ML. [IPCA chars]</li>
<li>Bryzgalova, Pelger & Zhu (2025 JF 80:2447-2506) — Forest through the Trees (AP-tree).</li>
<li>Lou, Polk & Skouras (2019 JFE 134:192-213) — A tug of war: overnight vs intraday. [idea2]</li>
<li>Bogousslavsky (2021 JFE 141:172-94); Akbas, Boehmer, Jiang & Koch (2022 JFE 145:850-875). [idea2]</li>
<li>Berkman, Koch, Tuttle & Zhang (2012 JFQA 47:715-41); Aboody et al. (2018 JFQA 53:485-505). [idea2 sentiment]</li>
<li>French (1980 JFE 8:55-69); Ariel (1990 JF 45:1611-26); Hood & Lesseig (2017 FRL 23:217-22). [gap/calendar]</li>
<li>Barroso & Santa-Clara (2015 JFE); Daniel & Moskowitz (2016 JFE). [momentum crash / target-vol]</li>
<li>Harvey, Liu & Zhu (2016 RFS) — t≥3 multiple-testing; McLean & Pontiff (2016 JF) — post-publication decay.</li>
</ul>"""

    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ALPHA STRATEGY — backtest results</title><style>{CSS}</style></head><body><div class="wrap">
<h1>ALPHA STRATEGY — backtest results dashboard</h1>
<div class="sub">CRSP US equities 2000–2025 · top3000 universe · monthly unless noted · cost 15bp/side
(net = gross − 2·c·turnover) · no look-ahead · tot_ret (delisting-safe) · derived results only,
raw licensed data never committed · generated {pd.Timestamp.now():%Y-%m-%d}</div>
{''.join(cards)}
<div class="card"><span class="tag info">conventions & references</span>
<h2>How to read / caveats</h2>
<p class="note">Returns are annualized decimals shown as %; Sharpe/Calmar/IC are ratios; turnover is per
rebalance period. Long-short = top minus bottom decile, equal-weight. Market hedge uses a rolling
past-only beta on mktrf (synthetic index futures), not actual derivatives. IPCA figures are in-sample.
Behavioral factors are oriented as reversal (long low-overnight / short high-overnight), so positive
IC/LS = the anomaly pays. Statistical significance ≠ investability: several signals pass t≥3 yet are
cost-negative after realistic turnover.</p>
{refs}</div>
</div></body></html>"""
    out = RESULTS / "dashboard.html"
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()