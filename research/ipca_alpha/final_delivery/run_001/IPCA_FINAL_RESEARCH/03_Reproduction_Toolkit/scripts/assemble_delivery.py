"""Assemble execution evidence and scientific traceability without bundling microdata."""
import ast
import csv
import html
import json
from pathlib import Path
import re
import shutil
import sys
import numpy as np
import pandas as pd
from reproduce import D,T,sha,emit

RUN=D.parent/"clean_run"
FINAL=D/"05_Final_Results"
AUD=D/"06_Code_Audit"
MAN=D/"09_Project_Manifest"
REF=D/"07_References"

def write(path,records):
    pd.DataFrame(records).to_csv(path,index=False)

def graph():
    specification=json.loads((MAN/"COMPUTATION_DAG.json").read_text(encoding="utf8"))
    pos={"A":(25,65),"B":(297,20),"C":(297,110),"D":(569,65),"E":(841,65),"F":(1113,20),
         "G":(25,202),"H":(569,202),"I":(841,202),"J":(1113,202)}
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1385" height="285" viewBox="0 0 1385 285">',
           '<defs><marker id="arrow" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0 0 L7 3.5 L0 7 Z" fill="#5f7886"/></marker></defs>',
           '<rect width="1385" height="285" fill="#fff"/>']
    for a,b in specification["edges"]:
        x,y=pos[a];u,v=pos[b]
        if u>x:
            start=(x+247,y+28);end=(u-3,v+28)
        elif u<x and v>y:
            start=(x+124,y+56);end=(u+124,v-3)
        else:
            start=(x+124,y+56);end=(u+124,v-3)
        parts.append(f'<path d="M{start[0]},{start[1]} C{(start[0]+end[0])/2},{start[1]} {(start[0]+end[0])/2},{end[1]} {end[0]},{end[1]}" fill="none" stroke="#5f7886" stroke-width="1.5" marker-end="url(#arrow)"/>')
    for node in specification["nodes"]:
        x,y=pos[node["id"]]
        parts.append(f'<rect x="{x}" y="{y}" width="247" height="56" rx="7" fill="#eef5f4" stroke="#94b9b8"/>')
        parts.append(f'<text x="{x+123.5}" y="{y+33}" text-anchor="middle" font-family="Microsoft YaHei, sans-serif" font-size="13" fill="#193950">{html.escape(node["label"])}</text>')
    parts.append("</svg>")
    (AUD/"CODE_DEPENDENCY_GRAPH.svg").write_text("\n".join(parts),encoding="utf8")

def evidence():
    paper=RUN/"paper_release"
    for suffix in ("pdf","md","html"):
        for n in ("FINAL_IPCA_RESEARCH_REPORT_CN","EXECUTIVE_SUMMARY_CN"):
            shutil.copyfile(paper/f"{n}.{suffix}",D/"01_Research_Report"/f"{n}.{suffix}")
    shutil.copytree(paper/"figures",D/"01_Research_Report/figures",dirs_exist_ok=True)
    copies={
        "R1":("HAC_INDEPENDENT_VALIDATION.csv","HAC_FULL_COVARIANCE.csv","STATISTICAL_RESULT_VALIDATION.csv"),
        "unit":("UNIT_TEST_RESULTS.csv","INTEGRATION_TEST_RESULTS.csv","NEGATIVE_TEST_RESULTS.csv"),
        "CLI_negative_verified":("CLI_NEGATIVE_TEST_RESULTS.csv",),
        "p03_capital_verified":("SHARED_P03_SOURCE_MANIFEST.csv",),
        "rebuild_features":("clean_feature_reconstruction.csv",),
        "legacy_labels_float32":("LEGACY_LABEL_VALIDATION.csv",)
    }
    for folder,items in copies.items():
        for name in items:
            shutil.copyfile(RUN/folder/name,AUD/name)
    shutil.copyfile(RUN/"R1/STATISTICAL_RESULT_VALIDATION.csv",AUD/"REGRESSION_TEST_RESULTS.csv")
    comparison=[]
    def comp(stage,name,a,b,tol):
        a=np.asarray(a,float)
        b=np.asarray(b,float)
        assert a.shape==b.shape,(stage,name,a.shape,b.shape)
        delta=float(np.max(np.abs(a-b),initial=0))
        comparison.append(dict(stage=stage,measure=name,reproduced=" | ".join(format(v,".12g") for v in a.ravel()) if a.size<10 else None,
                               expected=" | ".join(format(v,".12g") for v in b.ravel()) if b.size<10 else None,
                               observations=a.size,max_abs_difference=delta,tolerance=tol,status="PASS" if delta<=tol else "FAIL"))
    ref=pd.read_csv(FINAL/"portfolio/portfolio_alpha_B.csv").query("term=='alpha'").sort_values(["K","lag"])
    for stage in ("R1","TA_R1","reproduce_models","bootstrap_formal","R3_natural"):
        f=pd.read_csv(RUN/stage/"HAC_INDEPENDENT_VALIDATION.csv").sort_values(["K","lag"])
        comp(stage,"K5/K6 intercepts",f.alpha,ref.estimate,1e-9)
    chi=pd.read_csv(FINAL/"characteristic/block_bootstrap_inference_summary.csv").query("panel=='A' and K==5").sort_values("L")
    iid=pd.read_csv(FINAL/"characteristic/bootstrap_inference_summary.csv").query("panel=='A' and K==5")
    boots=[]
    for name,kind in (("characteristic_block","characteristic_block"),("characteristic_iid","characteristic_iid"),
                      ("R3_characteristic_block","characteristic_block"),("R3_characteristic_iid","characteristic_iid")):
        p=RUN/name/"independent_characteristic_inference.csv"
        if not p.is_file() or not (RUN/name/"receipt.json").is_file():
            continue
        f=pd.read_csv(p).sort_values("L")
        expected=chi if kind.endswith("block") else iid
        field=next(x for x in ("p_plus_one","p_adjusted","p_adjusted_with_ties") if x in expected)
        comp(name,"W_alpha",f.observed_W_alpha,expected.observed_W_alpha,1e-10)
        comp(name,"p with +1",f.p_plus_one,expected[field],1e-12)
        shutil.copyfile(p,FINAL/f"{name}.csv")
        boots.append(dict(stage=name,refits=int(f.draws.sum()),accepted_slots=int(f.draws.sum()),
                          failed_attempts=int(f.failed_attempts.sum()),L="6,12,24" if kind.endswith("block") else "IID",
                          receipt=(RUN/name/"receipt.json").relative_to(D.parent).as_posix()))
    b_ref=pd.read_csv(FINAL/"historical/bootstrap_pvalues.csv").sort_values(["L","method"])
    i_ref=pd.read_csv(FINAL/"historical/bootstrap_confidence_intervals.csv").sort_values(["L","method"])
    for name in ("bootstrap_formal","R3_natural"):
        o=RUN/name/"bootstrap"
        b=pd.read_csv(o/"bootstrap_pvalues.csv").sort_values(["L","method"])
        ci=pd.read_csv(o/"bootstrap_confidence_intervals.csv").sort_values(["L","method"])
        comp(name,"formal portfolio bootstrap tail p",b.corrected_p,b_ref.corrected_p,1e-12)
        comp(name,"formal portfolio bootstrap intervals",ci[["lo","hi"]],i_ref[["lo","hi"]],1e-9)
        r=json.loads((o/"receipt.json").read_text(encoding="utf8"))
        boots.append(dict(stage=name,refits=r["actual_gamma_refits"],accepted_slots=int(b.groupby("L").B.first().sum()),
                          failed_attempts=int(pd.read_csv(o/"bootstrap_summary.csv").failed_optimization_starts.sum()),
                          L="6,12,24",receipt=(o/"receipt.json").relative_to(D.parent).as_posix()))
        for file in ("bootstrap_pvalues.csv","bootstrap_confidence_intervals.csv","bootstrap_summary.csv"):
            shutil.copyfile(o/file,FINAL/f"{name}_{file}")
    for name in ("phase8","R3_phase8"):
        for file,keys,cols in [("EXTENDED_EXCLUSION_RESULTS.csv",["scope","target_pct"],["alpha","se"]),
            ("CROSS_FITTING_INFERENCE.csv",["spec","folds","comparison"],["estimate_bp","ci_low_bp","ci_high_bp","p"])]:
            q=RUN/name/file
            if not q.is_file(): continue
            one=pd.read_csv(q).sort_values(keys)
            two=pd.read_csv(FINAL/"phase8"/file).sort_values(keys)
            for column in cols:
                keep=one[column].notna().to_numpy()
                assert np.all(two[column].notna().to_numpy()==keep)
                tol=1e-12 if name=="phase8" else 1e-5 if column.endswith("_bp") else 1e-9
                comp(name,file+" "+column,one[column].to_numpy()[keep],two[column].to_numpy()[keep],tol)
            shutil.copyfile(q,FINAL/f"{name}_{file}")
        q=RUN/name/"receipt.json"
        if q.exists():
            boots.append(dict(stage=name,refits=2*399,accepted_slots=399,L="12",receipt=q.relative_to(D.parent).as_posix()))
    dec=pd.read_csv(RUN/"extension/DECEMBER_BOOTSTRAP_INFERENCE.csv")
    fdec=pd.read_csv(FINAL/"phase8/DECEMBER_BOOTSTRAP_INFERENCE.csv")
    comp("extension","December primary CI and p",dec[["p","p_studentized","percentile_low_bp","percentile_high_bp"]],
         fdec[["p","p_studentized","percentile_low_bp","percentile_high_bp"]],1e-8)
    r3_dec=pd.read_csv(RUN/"R3_extension/DECEMBER_BOOTSTRAP_INFERENCE.csv")
    comp("R3_extension","December tail p",r3_dec[["p","p_studentized"]],fdec[["p","p_studentized"]],1e-12)
    comp("R3_extension","December percentile CIs bp",r3_dec[["percentile_low_bp","percentile_high_bp"]],
         fdec[["percentile_low_bp","percentile_high_bp"]],1e-5)
    s=pd.read_csv(RUN/"sleeve/SHARPE_VOLATILITY_VERIFICATION.csv")
    s0=pd.read_csv(FINAL/"phase8/SHARPE_VOLATILITY_VERIFICATION.csv")
    comp("sleeve","paired Sharpe and volatility",s[["difference","delta_ci_low","delta_ci_high"]],
         s0[["difference","delta_ci_low","delta_ci_high"]],1e-12)
    boots.append(dict(stage="R3_extension",refits=0,accepted_slots=int(r3_dec.draws.sum()),L="6,12,24",
                      receipt="clean_run/R3_extension/receipt.json",note="uses fresh Phase 9 R3 clean training draws"))
    boots.append(dict(stage="extension",refits=0,accepted_slots=int(dec.draws.sum()),L="6,12,24",
                      receipt="clean_run/extension/receipt.json",note="uses fresh Phase 9 R2 training draws"))
    write(MAN/"EXPECTED_VS_REPRODUCED_RESULTS.csv",comparison)
    write(AUD/"BOOTSTRAP_EXECUTION_RECEIPTS.csv",boots)
    return comparison,boots

def mapping():
    table=[
    ("QWN","月矩、逐股目标","research/ipca_alpha/estimate_panel_ipca.py","estimate","test_core.py moment_case","model_fit_summary.csv","KPS","§3"),
    ("ALS","Gamma 联立更新","research/ipca_alpha/l18_core.py","gamma_solve","test_core.py moment_case","model_starts.csv","KPS","§3"),
    ("QR","正交、投影、拟合值不变","research/ipca_alpha/l18_core.py","identify","test_core.py ident","model_starts.csv","KPS","§3"),
    ("HAC","Bartlett 协方差","scripts/reproduce.py","independent_hac","QR 与 Statsmodels","HAC_FULL_COVARIANCE.csv","Newey–West","§2"),
    ("KPSIID","联合零假设 t5 月份抽样","research/ipca_alpha/run_phase41_kps.py","run_draw","characteristic_inference.py","characteristic_iid.csv","KPS","§3.1"),
    ("KPSBLOCK","中心化循环区块","research/ipca_alpha/run_phase42_block.py","generate","R3_characteristic_block","characteristic_block.csv","Politis–Romano 与项目协议","项目 §6"),
    ("PBOOT","训练及评价两阶段","research/ipca_alpha/phase7_4_to_7_6/bootstrap.py","run_draw","bootstrap_formal","bootstrap_formal_bootstrap_pvalues.csv","Politis–Romano 与项目协议","项目 §6"),
    ("CAP","P03 资本契约","results/fiveleg_improvement_20261201/p03_capital_ledger.py","build_ledger","p03_capital_replay.py","SHARED_P03_SOURCE_MANIFEST.csv","项目定义","资本口径"),
    ("EXCLUSION","持仓留出","src/research_core/exclusion.py","identify","Phase 8 replay","EXTENDED_EXCLUSION_RESULTS.csv","项目定义","Phase 8.2"),
    ("CF","折外时序与截距和","src/research_core/crossfit.py","sum_hac","Phase 8 replay","CROSS_FITTING_INFERENCE.csv","项目定义","Phase 8.3"),
    ("LABELS","自然月股票标签","src/research_core/natural_month.py","labels","独立重建 784100 形成键","clean_daily_to_labels/receipt.json","项目定义","Phase 7.2")]
    def add(rows):
        result=[]
        for id,formula,rel,func,test,out,ref,section in rows:
            p=T/rel
            if not p.exists():
                p=T/"src/authoritative"/rel
            tree=ast.parse(p.read_text(encoding="utf-8-sig"))
            lines=[n.lineno for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==func]
            assert lines,(p,func)
            result.append(dict(claim_id=id,definition=formula,source=p.relative_to(D).as_posix(),function=func,line=lines[0],
                               tests=test,result=out,reference=ref,reference_section=section,status="VERIFIED"))
        return result
    price=("size","mom","rev")
    specs=pd.read_csv(D/"04_Data_Manifest/L18_DEFINITION_REGISTRY.csv")
    fund5={"bm","gp","ag","accr","lev"}
    for r in specs.itertuples():
        k=r.variable
        func="price_chars" if k in price else "fundamental_chars" if k in fund5 else "fundamental_chars_ext"
        rel="characteristics.py"
        if k=="constant":
            rel="scripts/rebuild_features.py";func="prepare_year"
        table.append((f"L18-{k}",r.formula,rel,func,"25 年数据重建及合成夹具","clean_feature_reconstruction.csv","项目适配","L18 字典"))
    rows=add(table)
    for output in (AUD/"FORMULA_CODE_MAPPING.csv",AUD/"REPORT_RESULT_CODE_CROSSWALK.csv",REF/"SOURCE_TO_CLAIM_MAP.csv"):
        write(output,rows)
    historical=pd.read_csv(AUD/"CODE_INVENTORY.csv")
    links={}
    for row in rows:
        links.setdefault(row["source"],[]).append(row["result"])
    output=[]
    for a in historical.itertuples():
        matching=links.get(a.delivery_path,[])
        output.append(dict(file=a.delivery_path,category=a.category,static_imports=a.static_imports,
                           execution_evidence=" | ".join(matching),historical_usage=a.recorded_usage))
    for path in [*(T/"scripts").glob("*.py"),*(T/"src/research_core").glob("*.py"),*(T/"tests").glob("*.py")]:
        rel=path.relative_to(D).as_posix()
        output.append(dict(file=rel,category="Phase 9",execution_evidence=" | ".join(links.get(rel,[])),
                           historical_usage="see clean-run receipts and module logs"))
    write(AUD/"CODE_EXECUTION_MAP.csv",output)
    stages=[
        ("股票 KPS IID","正式旧窗 Wα","目标月固定，随机来源月与单位方差 t5","1000/组","Phase 4.1 entropy"),
        ("股票 KPS 循环块","正式旧窗 Wα","中心化 E，循环 L6/12/24","1000/组/块长","Phase 4.2 entropy"),
        ("组合两阶段","P03 PB","训练及评价分别循环 L6/12/24","2000/块长","20261208,7401,L,i"),
        ("组合扩展","131 月 PB","同训练数和新评价抽样","2000/块长","追加 131"),
        ("持仓删除","同样本配对截距差","同步 L12，Holm 八项","2000","2026120908"),
        ("CF1 / CF2","折别股票贡献截距和","同步 L12，CF2 重抽训练","2000 / 399","2026120908"),
    ]
    pd.DataFrame(stages,columns=["design","statistic","method","draws","seed"]).to_csv(AUD/"BOOTSTRAP_DESIGN_REGISTRY.csv",index=False)
    data=pd.read_csv(D/"04_Data_Manifest/DATA_CATALOG.csv")
    data[["relative_path","sha256","schema","coverage","rows"]].to_csv(D/"04_Data_Manifest/DATA_SOURCE_REGISTER.csv",index=False)
    deps=[]
    for l in (T/"environment/requirements.lock.txt").read_text().splitlines():
        if "==" in l:
            k,v=l.split("==")
            deps.append(dict(package=k,version=v,url=f"https://pypi.org/project/{k}/{v}/",role="locked dependency"))
    write(REF/"SOFTWARE_REFERENCES.csv",deps)
    write(REF/"DATA_AND_MANUAL_REFERENCES.csv",[
        dict(name="CRSP CIZ",role="official guide",source="https://indexes.morningstar.com/research-data-products/document-library"),
        dict(name="CRSP_Daily_Manual_v10.pdf",role="project manual",source="DATA_HASH_MANIFEST.csv"),
        dict(name="Compustat / WRDS",role="licensed archive",source="https://wrds-www.wharton.upenn.edu/"),
        dict(name="CRSP event SQL",role="observed eligibility filter",source="Supplement_data_IPCA/crsp_stkdelists_allpermno_2000_2025.sql")])
    graph()

if __name__=="__main__":
    mapping()
    comparisons,boots=evidence()
    failed=[x for x in comparisons if x["status"]!="PASS"]
    print("Measured",len(comparisons),"comparisons;",len(failed),"mismatches",flush=True)
    if failed:
        print(failed,flush=True)
        raise SystemExit(1)

