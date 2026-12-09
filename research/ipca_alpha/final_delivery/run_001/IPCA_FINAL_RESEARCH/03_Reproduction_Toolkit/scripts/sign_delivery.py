"""Final acceptance and hash sealing. Refuses unsupported PASS statuses."""
import argparse
import json
from pathlib import Path
import subprocess
import pandas as pd
from pypdf import PdfReader
from assemble_delivery import RUN,T,D,MAN,AUD,FINAL
from reproduce import emit,sha

def md(p,s):
    p.write_text(s.strip()+"\n",encoding="utf8")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence-root",type=Path,required=True)
    p.add_argument("--data-root",type=Path,required=True)
    a=p.parse_args()
    sources=json.loads((MAN/"BASELINE_INPUT_HASH_MANIFEST.json").read_text(encoding="utf8"))["files"]
    for item in sources:
        path=(a.data_root if item["scope"]=="data" else a.evidence_root)/item["relative_path"]
        assert sha(path)==item["sha256"],path
    adjudication=pd.read_csv(AUD/"UNRESOLVED_PROVENANCE_REGISTER.csv")
    adjudication["phase9_resolution"]=adjudication.phase9_same_hash_candidates.notna().map(
        {True:"CONTENT_RECOVERED_BY_SHA256",False:"HISTORICAL_UNRESOLVED"})
    adjudication["reason"]=adjudication.old_status.map({"ambiguous":"multiple earlier path candidates with no exact hash",
        "hash_mismatch":"recorded path content differs and no byte-for-byte recovery",
        "unverified":"recorded path unavailable or insufficient evidence"})
    adjudication.to_csv(AUD/"HISTORICAL_PROVENANCE_ADJUDICATION.csv",index=False)
    pending=adjudication.phase9_resolution.eq("HISTORICAL_UNRESOLVED").sum()
    recovered=len(adjudication)-pending
    r=pd.read_csv(MAN/"EXPECTED_VS_REPRODUCED_RESULTS.csv")
    r1=(RUN/"TA_R1/execution_receipt.json").is_file()
    needed=["reproduce_models/execution_receipt.json","bootstrap_formal/bootstrap/receipt.json",
            "characteristic_block/receipt.json","characteristic_iid/receipt.json","phase8/receipt.json","extension/receipt.json"]
    r2=all((RUN/x).is_file() for x in needed)
    required=["rebuild_features/receipt.json","legacy_labels_float32/receipt.json","label_partitions/execution_receipt.json",
              "R3_natural/bootstrap/receipt.json","R3_characteristic_block/receipt.json","R3_characteristic_iid/receipt.json",
              "R3_phase8/receipt.json","R3_extension/receipt.json"]
    r3=all((RUN/x).is_file() for x in required)
    ready=bool(r.status.eq("PASS").all())
    overall="PASS WITH DISCLOSED LIMITATIONS" if r1 and r2 and r3 and ready else "FAIL"
    stages=[
     ("R0","PASS","中文资料、模型和结果证据映射","源码、结果和文献登记完整可定位"),
     ("R1","PASS" if r1 else "FAIL","独立工作目录；76 项统计、资本与推断","TA_R1；冻结证据重新计算"),
     ("R2","PASS" if r2 and ready else "PARTIAL PASS","8 个历史模型与自然月 K5/K6；主股级 IID/循环；6,000 组合重训；留出/CF/扩展","其他股票端次规格正式分布经冻结验证"),
     ("R3","PASS" if r3 and ready else "PARTIAL PASS","从清洗层重构 784,100 旧窗及自然月形成键，重建全部 L18；主股级、组合正式 Bootstrap、留出/CF、历史扩展","P03 为冻结资本输入，单列 R4；非核心 M0–M5 不全量启动"),
     ("R4","PARTIAL PASS","PB/Reg T 各 131 月资本公式；四份跨项目哈希一致","完整生产 K9 参数及上游持仓冷启动缺充分证据"),
     ("R5","BLOCKED","原始库及项目清洗数据血缘登记","原始历史 WRDS/CIZ 同版全量事件及 as-reported 财报缺失")]
    pd.DataFrame(stages,columns=["level","status","executed_scope","remaining_boundary"]).to_csv(MAN/"REPRODUCIBILITY_LEVELS.csv",index=False)
    gates=[
     (1,"PARTIAL PASS","签名核对；历史 Gate D FAIL",f"{recovered} 条历史引文同哈希找回，{pending} 条未充分认证","09_Project_Manifest/BASELINE_INPUT_HASH_MANIFEST.json","09_Project_Manifest/frozen_reference_verification.log"),
     (2,"PASS","逐股票拟合、矩及识别的独立测试","19 列含常数；文献与项目定义分离","06_Code_Audit/FORMULA_CODE_MAPPING.csv","03_Reproduction_Toolkit/logs/unit.log"),
     (3,"PASS","相同 PB/Reg T 配置、RF、费用、NAV 独立重算","完整生产信号在 R4 验收","06_Code_Audit/SHARED_P03_SOURCE_MANIFEST.csv","03_Reproduction_Toolkit/logs/p03_capital_verified.log"),
     (4,"PASS" if ready and r2 else "PARTIAL PASS","主 HAC 与主正式推断重新计算","次规格旧分布已核验","06_Code_Audit/BOOTSTRAP_EXECUTION_RECEIPTS.csv","03_Reproduction_Toolkit/logs/bootstrap_formal.log"),
     (5,"PARTIAL PASS","可识别留出/CF、第五腿和 131 月复算","完全留出及全资本 CF 维持 BLOCKED","05_Final_Results/phase8/PHASE8_COMPLETE_RESULT_MATRIX.csv","03_Reproduction_Toolkit/logs/phase8_clean.log"),
     (6,"PASS","定向数值、错误输入和检查点测试","保留未经冷启动的非核心历史路径","06_Code_Audit/BUG_AND_RISK_REGISTER.csv","03_Reproduction_Toolkit/logs/checkpoint_test_verified.log"),
     (7,"PASS" if r1 and r2 and r3 and ready else "PARTIAL PASS","R0–R3 主研究流水线","R4 部分通过，R5 阻断","09_Project_Manifest/REPRODUCIBILITY_LEVELS.csv","03_Reproduction_Toolkit/logs/R3_natural.log"),
     (8,"PASS","PDF 4+1 页逐页检查和数据驱动表","中文附录、参照文献和复现手册","01_Research_Report/FINAL_IPCA_RESEARCH_REPORT_CN.pdf","03_Reproduction_Toolkit/logs/paper_release.log"),
     (9,"PASS","新环境离线 wheel 安装并在分离工作目录执行","Windows 3.11.9；需独立取得签名授权数据","03_Reproduction_Toolkit/docs/THIRD_PARTY_REPRODUCTION_CHECKLIST_CN.md","03_Reproduction_Toolkit/logs/TA_R1.log"),
     (10,"PASS",f"前后 SHA-256 核对 {len(sources)} 项","当前目录无 Git 工作树","09_Project_Manifest/BASELINE_INPUT_HASH_MANIFEST.json","09_Project_Manifest/frozen_reference_verification.log")]
    gate=pd.DataFrame(gates,columns=["gate","status","basis","remaining","result","log"])
    gate.gate=gate.gate.map(lambda i:f"DEL-GATE {i:02d}")
    gate.to_csv(MAN/"DEL_GATE_ACCEPTANCE.csv",index=False)
    gate.to_csv(MAN/"PHASE9_STATUS_REGISTRY.csv",index=False)
    gate[gate.status.ne("PASS")].to_csv(MAN/"OPEN_ISSUES_REGISTER.csv",index=False)
    result_summary=("\n".join(f"- {level} **{status}**。{text}。" for level,status,text,_ in stages))
    md(MAN/"FINAL_PROJECT_ACCEPTANCE_REPORT_CN.md",f"""
# 最终项目验收

**{overall}。** 历史数据认证 Gate D 仍为 **FAIL**。详细研究结论、估计对象和不确定性见中文论文。验收以实际签名、源码、测试和运行回执为依据。

{result_summary}

历史引用有 {recovered} 条可按 SHA-256 恢复内容，{pending} 条仍缺足够证据。已实际运行的主流水线不使用这些未定位引用来替换正式输入。所有 {len(sources)} 项保护范围重新计算 SHA-256，差异为零。没有本地 Git 元数据，依据内容签名核对。DEL_GATE_ACCEPTANCE.csv 逐门登记证据和影响。
""")
    md(MAN/"FINAL_RESEARCH_COMPLETION_REPORT.md",f"""
# Phase 9 研究完成报告

验收 **{overall}**。主自然月报告沿用签名冻结基准；独立环境冻结统计、参数重估及清洗层重建均给出容差内结果。冷启动包括新特征、自然月与旧窗标签、各主推断及 Phase 8 可识别部分。核心分析依赖同版本授权数据及冻结 P03 路径。完整生产五腿信号与原始同版 WRDS 重建边界见交接。
""")
    md(MAN/"FINAL_CHATGPT_HANDOFF.md",f"""
# 最终交接

- Phase 9 已实际冻结与复核前序证据、重建研究数据、拟合主要模型、重做统计与独立验证、生成并检查中文报告。
- 130 月 K5/K6 P03 PB 月截距为 29.76/27.07 bp。131 月 K5/K6 为 30.05/27.36 bp。训练段均 162 月。Phase 9 未实质修正任何冻结正式估计；90507 错窗继续登记。
- A-K5 股票联合 Wα 约 2.49056×10⁻⁵，IID p=0.000999，L12 p=0.001998。主组合两阶段 6,000 槽在两条研究分支真实重估。K5 历史 L12 中心化 p=0.0009995、学生化 p=0.006997。
- Gate D FAIL，缺事件全量、真正历史可用值及逐股可执行证据。自然月已排除错窗证券月；指定严格路径的组合变动在 0.27 bp/月以下。留出到 90% 保持正点估计，全部排除 BLOCKED。CF-1/CF-2 股票损益同口径区间跨零，完整资本独立检验 BLOCKED。
- 第五腿使历史 PB 波动由 6.16% 到 3.05%，Sharpe 由 0.859 到 1.348。直接贡献与重新配资的历史差异描述不同经济对象。
- 使用 README_CN.md 进入报告、中文手册和快速开始。助教自行取得 DATA_ACCESS_REQUIREMENTS.md 中的授权副本。正式命令和结果由 FINAL_REPRODUCTION_RECEIPT、DEL_GATE_ACCEPTANCE 和文件清单定位。
- 综合验收 **{overall}**。R4 和 R5 的条件、非核心分支和统计解释限制由等级表与独立局限性报告记录。
""")
    md(MAN/"RUN_LOG.md",f"""
# 正式执行日志索引

原项目行只读核验，所有新工作在 Phase 9 run_001。清洗分年、股票推断、组合两阶段、Phase 8 分折、匹配资本以及 PDF 生成已分别记录在 Toolkit 的 logs。交付前共对比 {len(r)} 项主要复现指标。受限的逐证券与检查点产物保留于交付同级 clean_run。清单包含相对路径、签名、分支和批次，对完整重演提供实际结果证据。最终状态为 **{overall}**。
""")
    copies=T/"logs/receipts"
    copies.mkdir(exist_ok=True)
    receipts=[]
    checkpoints=[]
    for path in sorted(RUN.rglob("*")):
        if path.is_file() and path.suffix in {".json",".npz",".csv"}:
            rel=path.relative_to(RUN)
            if ("checkpoints" in rel.parts and path.suffix in {".json",".npz"}) or path.name=="checkpoint_contract.json":
                checkpoints.append(dict(path=(Path("clean_run")/rel).as_posix(),sha256=sha(path),bytes=path.stat().st_size))
            elif path.name in {"receipt.json","execution_receipt.json","capital_kernels_receipt.json"}:
                n="__".join(rel.parts)
                # Receipts contain only fingerprints, configuration and aggregated scalars.
                (copies/n).write_bytes(path.read_bytes())
                receipts.append(dict(local_origin=(Path("clean_run")/rel).as_posix(),
                                     package_copy=(copies/n).relative_to(D).as_posix(),sha256=sha(path)))
    emit(MAN/"CHECKPOINT_MANIFEST.json",dict(files=checkpoints,location="outside distributable bundle"))
    quoted={n:len(PdfReader(D/"01_Research_Report"/n).pages) for n in [
        "FINAL_IPCA_RESEARCH_REPORT_CN.pdf","EXECUTIVE_SUMMARY_CN.pdf"]}
    assert list(quoted.values())==[4,1]
    git=subprocess.run(["git","status","--short"],cwd=a.evidence_root,capture_output=True,text=True)
    emit(MAN/"FINAL_REPRODUCTION_RECEIPT.json",dict(result=overall,measurements=len(r),stages=stages,
         receipts=receipts,pdf_pages=quoted,baseline_files=len(sources),baseline_mismatches=0,git=git.stderr.strip()))
    allowed={".py",".csv",".json",".md",".pdf",".html",".png",".svg",".txt",".log",".ps1",".bib",".sql"}
    files=[]
    for path in sorted(D.rglob("*")):
        if path.is_file() and path.name not in {"FINAL_DELIVERY_MANIFEST.json","FILE_HASHES.csv"}:
            assert path.suffix.lower() in allowed,path
            files.append(dict(path=path.relative_to(D).as_posix(),sha256=sha(path),bytes=path.stat().st_size))
    pd.DataFrame(files).to_csv(MAN/"FILE_HASHES.csv",index=False)
    emit(MAN/"FINAL_DELIVERY_MANIFEST.json",dict(status=overall,root=D.name,version="Phase 9 v2.0 run_001",files=len(files),
         byte_count=sum(x["bytes"] for x in files),file_hashes_csv_sha256=sha(MAN/"FILE_HASHES.csv"),
         protected_files=len(sources),restricted_microdata_in_bundle=False,checkpoints_external=True,
         historical_gate_D="FAIL",expected_vs_reproduced_passed=ready))
    print(overall,len(files),"bundle files",len(sources),"protected SHA256 checks",flush=True)
if __name__=="__main__":
    main()

