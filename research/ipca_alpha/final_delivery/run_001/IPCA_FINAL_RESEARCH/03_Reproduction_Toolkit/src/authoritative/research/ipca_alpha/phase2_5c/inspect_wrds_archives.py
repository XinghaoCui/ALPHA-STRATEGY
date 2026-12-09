"""Read-only RAR listing, integrity testing and small-manifest inspection.

No e/x extraction commands are permitted. Only derived inspection evidence is
written in this script's research directory. Dataset members are never exported.
"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import ast,csv,hashlib,io,json,re,subprocess

OUT=Path(__file__).resolve().parent
BASE=Path(r'E:\Alpha lab data\Data')
UNRAR=Path(r'C:\Program Files\WinRAR\UnRAR.exe')
TZ=timezone(timedelta(hours=8))

def save(path,data):
    if isinstance(data,str):data=data.encode('utf-8')
    if path.exists():
        if path.read_bytes()!=data:raise RuntimeError('Preserve existing inspection output: '+str(path))
        return
    path.write_bytes(data)

def js(path,obj):save(path,json.dumps(obj,ensure_ascii=False,indent=2))
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()

def decode(raw):
    try:return raw.decode('utf-8')
    except UnicodeDecodeError:return raw.decode('gb18030',errors='replace')

def command(command,archive,member=None):
    assert command in ['lt','p','t']
    args=[str(UNRAR),command,'-cfg-','-p-','-c-']
    if command=='p':
        assert member=='_manifest.json','Only the small metadata manifest may be streamed'
        args.append('-inul')
    if command=='t':args.append('-idp')
    args.append(str(archive))
    if member:args.append(member)
    return subprocess.run(args,capture_output=True,check=False)

def members(text,archive):
    fields={'名称':'path','Name':'path','大小':'uncompressed_bytes','Size':'uncompressed_bytes',
        '打包大小':'packed_bytes','Packed size':'packed_bytes','类型':'type','Type':'type',
        '已修改':'modified_member','Modified':'modified_member','CRC32':'crc32','压缩':'compression','Compression':'compression'}
    rows=[];row=None
    for line in text.splitlines():
        line=line.strip()
        if ':' not in line:continue
        key,value=line.split(':',1);key=key.strip();value=value.strip()
        if key not in fields:continue
        f=fields[key]
        if f=='path':
            if row:rows.append(row)
            row=dict(archive=archive,path=value)
        elif row is not None:row[f]=int(value) if f in ['uncompressed_bytes','packed_bytes'] else value
    if row:rows.append(row)
    assert rows and all('uncompressed_bytes' in x for x in rows)
    assert len({x['path'] for x in rows})==len(rows)
    for x in rows:
        x['is_directory']=x.get('type') in ['目录','Directory']
        x['nested_archive']=x['path'].lower().endswith(('.rar','.zip','.7z','.tar','.tgz','.gz','.bz2','.xz','.zst'))
    return rows

def main():
    originals=json.loads((OUT/'archive_metadata.json').read_text(encoding='utf-8'))
    allrows=[];archives=[];metadata={}
    for old in originals:
        p=Path(old['path']);before=p.stat()
        assert before.st_size==old['bytes'] and before.st_mtime_ns==old['mtime_ns']
        with p.open('rb') as f:signature=f.read(8)
        assert signature==b'Rar!\x1a\x07\x01\x00'
        text=(OUT/(p.stem+'_technical_listing.txt')).read_text(encoding='utf-8')
        assert old['list_exit_code']==0
        rows=members(text,p.name);allrows+=rows
        m=next(x for x in rows if x['path']=='_manifest.json')
        assert m['uncompressed_bytes']<=100000
        result=command('p',p,'_manifest.json');assert result.returncode==0
        assert len(result.stdout)==m['uncompressed_bytes']
        manifest=json.loads(result.stdout.decode('utf-8-sig'))
        # Save interpreted metadata, not a copy of the archive's member file.
        if 'tables' in manifest:
            selected={k:{field:v.get(field) for field in ['rows','cols','written_at','script_sha','params','file_sha256']} for k,v in manifest['tables'].items()}
            metadata[p.name]={'metadata_member':'_manifest.json','tables':selected,'column_names_supplied':False}
        else:metadata[p.name]={'metadata_member':'_manifest.json','values':manifest,'column_names_supplied':False}
        test=command('t',p)
        save(OUT/(p.stem+'_integrity_test.log'),decode(test.stdout)+decode(test.stderr))
        after=p.stat();assert before.st_size==after.st_size and before.st_mtime_ns==after.st_mtime_ns
        archive=dict(path=str(p),format='RAR5 (signature + utility listing)',bytes=before.st_size,
            modified_asia_shanghai=datetime.fromtimestamp(before.st_mtime,TZ).isoformat(),
            modified_utc=datetime.fromtimestamp(before.st_mtime,timezone.utc).isoformat(),
            sha256=digest(p),listed_members=len(rows),files=sum(not x['is_directory'] for x in rows),
            directory_entries=sum(x['is_directory'] for x in rows),nested_archives=[x['path'] for x in rows if x['nested_archive']],
            total_uncompressed_bytes=sum(x['uncompressed_bytes'] for x in rows),test_exit_code=test.returncode,
            integrity='PASS (UnRAR t; no member files written)' if test.returncode==0 else 'FAIL',archive_size_mtime_unchanged=True)
        archives.append(archive)
        print(p.name,'members',len(rows),'integrity exit',test.returncode,flush=True)
    fields=['archive','path','type','is_directory','uncompressed_bytes','packed_bytes','modified_member','crc32','compression','nested_archive']
    stream=io.StringIO();w=csv.DictWriter(stream,fieldnames=fields);w.writeheader();w.writerows(allrows);save(OUT/'archive_inventory.csv',stream.getvalue())
    js(OUT/'archive_manifest_metadata.json',metadata)
    # Resolve query provenance without importing the downloader or connecting WRDS.
    source=BASE/'Data/Code/_crsp/DataExtraction.py';tree=ast.parse(source.read_text(encoding='utf-8-sig'))
    sql=None
    for node in tree.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='SQL_DAILY' for t in node.targets):sql=ast.literal_eval(node.value)
    assert isinstance(sql,str)
    sqlsha=hashlib.sha256(sql.encode()).hexdigest()[:12]
    declared=metadata['crsp_daily_raw.rar']['values']['sql_sha']
    querymatch=sqlsha==declared
    querycols=['permno','date','ticker','primaryexch','prcflg','prc','open','high','low','close','ret','vol','shrout','delflg']
    provenance=dict(script_path=str(source),script_sha256=digest(source),literal_SQL_DAILY_sha12=sqlsha,
        archived_manifest_sql_sha=declared,query_fingerprint_matches=querymatch,
        derived_query_sources=['crsp.dsf_v2','crsp.stksecurityinfohist'] if querymatch else [],
        declared_query_output_columns=querycols if querymatch else [],
        limitation='Query provenance is not an independent physical Parquet footer/schema check. No binary dataset member was streamed or extracted.')
    js(OUT/'daily_query_provenance.json',provenance)
    monthnames=sorted(x['path'] for x in allrows if x['archive']=='crsp_daily_raw.rar' and re.fullmatch(r'\d{4}-\d{2}\.parquet',x['path']))
    tokens=['stkdelists','delisting','dsf_v2','crsp_daily','securityinfohist','comp_funda','comp_fundq','crsp_secinfo']
    hits={token:[dict(archive=x['archive'],member=x['path']) for x in allrows if token in x['path'].lower()] for token in tokens}
    js(OUT/'archive_search_results.json',hits)
    event_candidates=[x for x in allrows if re.search('stkdelists|delisting|delist',x['path'],re.I)]
    js(OUT/'archive_inspection_summary.json',dict(date='2026-12-04 Asia/Shanghai',utility=str(UNRAR),archives=archives,
        daily_monthly_files=len(monthnames),daily_first_file=monthnames[0],daily_last_file=monthnames[-1],event_candidate_members=event_candidates,
        metadata_read='Only _manifest.json members streamed in memory; no dataset members or nested archives extracted',
        physical_schema_read=False,gate_D_passed=False,no_packages_installed=True))
    def md(rows,cols):
        return '| '+' | '.join(cols)+' |\n| '+' | '.join(['---']*len(cols))+' |\n'+'\n'.join('| '+' | '.join(str(r.get(c,'')) for c in cols)+' |' for r in rows)+'\n'
    comp_rows=[x for x in allrows if x['archive']=='compustat_raw.rar']
    comp_tables=metadata['compustat_raw.rar']['tables']
    table_rows=[dict(filename=k+'.parquet',rows=v['rows'],columns=v['cols'],written_at=v['written_at']) for k,v in comp_tables.items()]
    report='''# WRDS RAR归档只读检查报告

检查日期：2026-12-04（Asia/Shanghai）。范围仅归档清单、完整性和元数据检查。

## 1. 结论

**两个包均未发现可识别的原始CRSP StkDelists事件级数据集；不能据此关闭Gate D。** Compustat包包含财务与证券属性/标识历史文件，CRSP包包含按月分片的证券日频文件及manifest。完整成员清单及元数据没有StkDelists/delisting事件表条目，也没有嵌套归档。

未解压到磁盘或导出数据集成员。仅将两个小型_manifest.json以内存流读取并生成检查摘要；UnRAR t在内存中作完整性测试，不写出成员文件。未读取Parquet二进制成员的footer/数据页，因此未冒称物理schema已独立认证。文件名/manifest/provenance支持的结论与未确认项分开列出。

## 2. 归档存在、格式、完整性及文件信息

工具：`'''+str(UNRAR)+'''`，UNRAR 6.11 x64；没有安装任何软件。

两个文件的8字节签名均为`52 61 72 21 1A 07 01 00`，与技术清单中的RAR5一致。列表命令lt与无文件输出的测试命令t均带-cfg-、-p-、-c-；metadata读取使用p -inul，仅允许_manifest.json。未执行e或x。

'''+md(archives,['path','bytes','modified_asia_shanghai','listed_members','directory_entries','total_uncompressed_bytes','integrity'])+'''
UTC修改时间及完整SHA256见archive_inspection_summary.json；两包检查前后大小及mtime均未改变。完整性PASS仅说明UnRAR测试未检出成员解码/CRC错误，不保证WRDS内容完整、来源认证或研究定义正确。

## 3. 全部内部文件、目录与未压缩大小

两包均为根目录平铺，没有显式目录成员或内部子目录，无.rar/.zip/.7z/.tar等嵌套文件。完整逐成员的内部路径、未压缩/压缩字节数、修改时间、CRC32、压缩方法，全部列于[archive_inventory.csv]('''+str(OUT/'archive_inventory.csv').replace('\\','/')+''')，并保存两份原始技术清单。这是全成员清单，不是仅列相关文件的筛选结果。

Compustat包的全部成员：

'''+md(comp_rows,['path','uncompressed_bytes','packed_bytes','crc32'])+'''
CRSP包为'''+str(len(monthnames))+'''个`YYYY-MM.parquet`文件，加`_manifest.json`，共'''+str(next(x['listed_members'] for x in archives if x['path'].endswith('crsp_daily_raw.rar')))+'''个成员。最早文件`'''+monthnames[0]+'''`，最晚`'''+monthnames[-1]+'''`。归档物理排列不按月排序，不能仅凭首/末列表行判断覆盖。所有逐月文件及其大小见CSV全清单；不在报告正文重复数百行。

## 4. 数据集文件、频率与表面覆盖

'''+md(table_rows,['filename','rows','columns','written_at'])+'''
以上行数/列数来自包内manifest，未通过成员数据扫描重新计数。`comp_funda.parquet`为年度财务数据，`comp_fundq.parquet`为季度财务数据；manifest下载参数为1958-01-01至2025-12-31，证券信息起点1950-01-01。参数不等于实际每表最小/最大日期，本次不凭旧项目描述补写实际季度起点。

`comp_sec_history.parquet`和`comp_sec_idhist.parquet`是公司证券属性/标识区间历史；`crsp_secinfo.parquet`是证券历史属性，不是退市事件表。`crsp_dsi.parquet`、`crsp_dsi_ciz.parquet`为市场日指标，`ff_fivefactors.parquet`为日频因子，均不是证券级StkDelists。

CRSP manifest声明download_start=1957-12-01、last_date=2025-12-31、n_months=817；与按月成员数量/文件名一致。它是**日频证券观测按月打包**，不是每月一条记录；逐日覆盖及缺失日数本次未认证。Compustat季度文件manifest显示2026-12-04更新、1,877,474行55列；没有将此版本导入或覆盖当前研究数据。

## 5. 文件名搜索和来源

StkDelists/stkdelists/delisting/delist搜索均无成员命中；DSF_V2、securityinfohist亦无同名字面成员。不能因为文件名没有DSF_V2就断言没有日频数据：本包用YYYY-MM命名。

CRSP包内manifest的sql_sha为`'''+declared+'''`。本地DataExtraction.py中SQL_DAILY字面量计算hash前12位为`'''+sqlsha+'''`，匹配结果为`'''+str(querymatch)+'''`。'''+('该查询来源为crsp.dsf_v2 JOIN crsp.stksecurityinfohist，因此支持这些月文件的日频/证券历史来源解释。' if querymatch else '未据本地脚本推断归档成员来源。')+'''

实际相关文件为`comp_funda.parquet`、`comp_fundq.parquet`、`crsp_secinfo.parquet`及完整CSV中列明的817个逐月Parquet；不是只认文件夹名。全部搜索结果见archive_search_results.json。

## 6. Schema与事件字段

两个包都包含_manifest.json，但没有独立schema文件或列名字典。Compustat manifest只提供cols数量，CRSP manifest只提供SQL指纹/下载范围，不能从列数认证字段名。

'''+('与CRSP manifest匹配的下载SQL声明输出：`'+', '.join(querycols)+'`。其中`ret`为日收益，`delflg`是日级标记，均不等同事件级DelRet和DelistingDt。这是匹配的SQL来源证据，不是对每个Parquet实际物理列的footer验证。' if querymatch else '由于SQL来源未认证，不推断日频列名。')+'''

| StkDelists所需字段 | 本次可确认情况 |
|---|---|
| PERMNO | 匹配的日频SQL中有permno；未发现事件表，不能据此认证事件级主键 |
| DelistingDt | 无事件成员/事件schema元数据可确认；日频date不能替代 |
| DelRet | 无事件成员/事件schema元数据可确认；日频ret/delflg不能替代 |
| DelActionType | 未发现可确认的事件schema |
| DelStatusType | 未发现可确认的事件schema |
| DelReasonType | 未发现可确认的事件schema |
| DelPaymentType | 未发现可确认的事件schema |
| DelAmtDt / DelNextDt | 未发现可确认的事件schema，不能声称可用 |
| 其它事件字段 | 未发现字段字典，未作猜测 |

没有把已有clean日频文件中的嵌入delret或证券终止日当作原始StkDelists记录。严格来说，本次未打开数据成员，结论是“归档清单及可用元数据未包含可确认的事件表”，不是对匿名数据内容作无依据的穷尽断言。

## 7. 是否需要额外WRDS数据

**若没有其它本地原始事件文件，仍需单独取得CRSP StkDelists事件级导出。** 不需要为这个缺口重新下载整个DSF_V2、Compustat年报/季报或清洗全部日频。

建议后续请求表`crsp.stkdelists`，至少字段`permno, delistingdt, delret, delactiontype, delstatustype, delreasontype, delpaymenttype`；若该WRDS版本提供`delamtdt, delnextdt`及其它金额/支付相关字段，一并保留原字段与schema，不凭猜测认定它们一定存在。标识符和日期窗口沿用最终Phase2.5输出的remaining_source_data_request.json，退市实际事件日需能与最后交易日、原持有实现日分别对齐。

本次没有连接WRDS或启动下载。后续只应在明确授权下补缺失事件表；包内817个月原始日文件可用于未来有授权的日收益/原始缺失来源审计，但本次不解压、不导入、不改研究输入。

## 8. 停止点与保护

已完成只读归档盘点、CRC/解码测试和小型manifest检查。仅在research/ipca_alpha/phase2_5c生成报告、脚本和检查证据；不修改M0、最终M1、M2–M5、生产策略或原始数据。未安装包、未估计IPCA/Bootstrap/优化、未提交或上传。**Gate D未通过，也没有因本次归档可读而被标为通过。至此停止。**
'''
    save(OUT/'archive_inspection_report.md',report)
    evidence=[dict(path=str(p),bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(OUT.iterdir()) if p.is_file() and p.name!='inspection_evidence_manifest.json']
    js(OUT/'inspection_evidence_manifest.json',dict(archives=archives,evidence=evidence,utility=str(UNRAR),extraction_to_disk=False,gate_D_passed=False))
    print('Inspection report complete; identifiable StkDelists member count',len(event_candidates),'; stopped.',flush=True)

if __name__=='__main__':main()
